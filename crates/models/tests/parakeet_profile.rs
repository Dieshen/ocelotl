//! Where a live-sized Parakeet window spends its time.
//!
//! Live transcription feeds short windows (15 s by default in the consumer this
//! targets, about 188 encoder rows), one at a time. At that size the stage
//! benchmark shows the cost is not where the whole-file numbers put it: thread
//! count barely matters, and the encoder carries a per-call floor. These tests
//! measure the hypotheses behind that, from the public API only, so the library
//! is not instrumented and its numbers are not disturbed by the measuring.
//!
//! | test | question |
//! |---|---|
//! | `encoder_row_sweep` | does cost step at the 32-row parallel threshold? (H1) |
//! | `gemm_shapes_scaling` | do the encoder's GEMM shapes scale with threads at 188 rows? (H2) |
//! | `non_gemm_ops_per_window` | how much do the scalar activations and norms cost? (H3) |
//! | `decode_step_split` | prediction network vs joint per step, and how many steps are blanks (H6) |
//! | `window_attribution` | how much of a 15 s window the above explains |
//!
//! Every test is `#[ignore]`d: run them alone on an idle machine.
//!
//! Opt-in:
//!   `OCELOTL_PARAKEET_WEIGHTS`   path to `model.safetensors`
//!   `OCELOTL_PARAKEET_REF_DIR`   dir holding the `parity_*_audio.f32` fixtures
//!   `OCELOTL_PARAKEET_BENCH_THREADS`  thread count for the "many" column (default: host parallelism)

mod common;

use common::{
    backend_mode_name, bench_threads, best_of, env_path, read_f32, synthetic, threaded_backend,
};
use ocelotl_kernels::activation::glu_halves;
use ocelotl_kernels::mlp::silu_inplace;
use ocelotl_kernels::{KernelBackend, layer_norm_whisper_scalar, softmax};
use ocelotl_models::parakeet::audio::{
    PARAKEET_SAMPLE_RATE_HZ, parakeet_log_mel, parakeet_log_mel_on,
};
use ocelotl_models::parakeet::decoder::{
    BLANK, JOINT_HIDDEN, JOINT_WIDTH, PRED_HIDDEN, PRED_LAYERS, PredNetState, TdtConfig,
    greedy_decode, joint_step, prednet_step, project_encoder,
};
use ocelotl_models::parakeet::encoder::{EncoderShape, encode};
use ocelotl_models::parakeet::model::ParakeetModel;
use ocelotl_models::parakeet::subsample::subsample;

const WINDOW_SECONDS: usize = 15;
const BLOCKS: usize = 24;

struct Fixture {
    model: ParakeetModel,
    ref_dir: std::path::PathBuf,
}

fn fixture() -> Option<Fixture> {
    let (Some(weights), Some(ref_dir)) = (
        env_path("OCELOTL_PARAKEET_WEIGHTS"),
        env_path("OCELOTL_PARAKEET_REF_DIR"),
    ) else {
        eprintln!("skipping: set OCELOTL_PARAKEET_WEIGHTS and OCELOTL_PARAKEET_REF_DIR");
        return None;
    };
    let model = ParakeetModel::from_safetensors(&weights).expect("load model");
    Some(Fixture { model, ref_dir })
}

/// Subsampled encoder input for the first `seconds` of the long fixture.
fn encoder_input(fx: &Fixture, seconds: usize, kernels: &dyn KernelBackend) -> (Vec<f32>, usize) {
    let audio = read_f32(&fx.ref_dir.join("parity_long_quiet_audio.f32"));
    let n = (seconds * PARAKEET_SAMPLE_RATE_HZ as usize).min(audio.len());
    let features = parakeet_log_mel(&audio[..n]).expect("mel");
    let sub = subsample(
        &features,
        &fx.model.weights().subsample,
        EncoderShape::default().d_model,
        kernels,
    )
    .expect("subsample");
    (sub.values, sub.frames)
}

fn encode_secs(fx: &Fixture, input: &[f32], rows: usize, kernels: &dyn KernelBackend) -> f64 {
    let d = EncoderShape::default().d_model;
    best_of(3, || {
        let mut h = input[..rows * d].to_vec();
        encode(
            &mut h,
            rows,
            EncoderShape::default(),
            &fx.model.weights().blocks,
            kernels,
        )
        .expect("encode");
    })
    .0
}

/// H1: encoder cost per row count, 1 thread vs many.
///
/// If the "floor" is the whole encoder falling back to one thread below the
/// parallel threshold, the many-thread column jumps down between 31 and 33 rows
/// and the 1-thread column does not.
#[test]
#[ignore = "profile: run alone on an idle machine"]
fn encoder_row_sweep() {
    let Some(fx) = fixture() else { return };
    let many = bench_threads();
    let one = threaded_backend(1);
    let pool = threaded_backend(many);
    let (input, frames) = encoder_input(&fx, 30, &pool);
    eprintln!(
        "PROFILE encoder_row_sweep backend={} many={many}",
        backend_mode_name()
    );
    eprintln!(
        "{:>6} {:>10} {:>10} {:>12} {:>9}",
        "rows", "1t_s", "many_s", "many_ms/row", "speedup"
    );
    for rows in [8usize, 16, 31, 32, 33, 64, 128, 188, 375] {
        if rows > frames {
            continue;
        }
        let s1 = encode_secs(&fx, &input, rows, &one);
        let sn = encode_secs(&fx, &input, rows, &pool);
        eprintln!(
            "{rows:>6} {s1:>10.3} {sn:>10.3} {:>12.2} {:>8.2}x",
            sn * 1000.0 / rows as f64,
            s1 / sn
        );
    }
}

/// One linear shape the encoder issues, and how many times per window.
struct LinearShape {
    name: &'static str,
    rows: usize,
    inp: usize,
    out: usize,
    per_block: usize,
}

fn encoder_linears(rows: usize) -> Vec<LinearShape> {
    let s = EncoderShape::default();
    let (d, f) = (s.d_model, s.ffn);
    vec![
        LinearShape {
            name: "ffn up d->ffn",
            rows,
            inp: d,
            out: f,
            per_block: 2,
        },
        LinearShape {
            name: "ffn down ffn->d",
            rows,
            inp: f,
            out: d,
            per_block: 2,
        },
        LinearShape {
            name: "q,k,v,o,pw2 d->d",
            rows,
            inp: d,
            out: d,
            per_block: 5,
        },
        LinearShape {
            name: "pw1 d->2d",
            rows,
            inp: d,
            out: 2 * d,
            per_block: 1,
        },
        LinearShape {
            name: "pos (2r-1) d->d",
            rows: 2 * rows - 1,
            inp: d,
            out: d,
            per_block: 1,
        },
    ]
}

fn time_linear(shape: &LinearShape, kernels: &dyn KernelBackend) -> f64 {
    let x = synthetic(shape.rows * shape.inp, 1);
    let w = synthetic(shape.out * shape.inp, 2);
    let mut out = vec![0.0_f32; shape.rows * shape.out];
    best_of(5, || {
        kernels
            .linear_out_by_in(&x, shape.rows, shape.inp, &w, shape.out, None, &mut out)
            .expect("linear");
    })
    .0
}

/// H2: GFLOP/s of each encoder linear shape at a 15 s window, across threads.
///
/// Flat GFLOP/s from 8 to 32 threads on the big shapes would mean the GEMM is
/// limited by memory traffic or scheduling, not by core count.
#[test]
#[ignore = "profile: run alone on an idle machine"]
fn gemm_shapes_scaling() {
    let rows = 188;
    eprintln!(
        "PROFILE gemm_shapes_scaling backend={} rows={rows}",
        backend_mode_name()
    );
    let threads = [1usize, 8, 16, 24, bench_threads()];
    eprint!("{:<20}", "shape");
    for t in threads {
        eprint!(" {:>11}", format!("{t}t GF/s"));
    }
    eprintln!();
    let backends: Vec<_> = threads.iter().map(|&t| threaded_backend(t)).collect();
    for shape in encoder_linears(rows) {
        let flop = 2.0 * (shape.rows * shape.inp * shape.out) as f64;
        eprint!("{:<20}", shape.name);
        for b in &backends {
            let s = time_linear(&shape, b);
            eprint!(" {:>11.1}", flop / s / 1e9);
        }
        eprintln!();
    }
}

/// Seconds per 15 s window spent in the encoder's scalar, serial element-wise
/// work, at the counts the encoder issues them (24 blocks).
fn non_gemm_seconds(rows: usize) -> Vec<(&'static str, f64)> {
    let s = EncoderShape::default();
    let (d, f, heads) = (s.d_model, s.ffn, s.heads);
    let mut silu = synthetic(rows * f, 3);
    let (t_silu, _) = best_of(3, || {
        for _ in 0..2 * BLOCKS {
            silu_inplace(&mut silu);
        }
    });
    let x = synthetic(rows * d, 4);
    let (w, b) = (vec![1.0_f32; d], vec![0.0_f32; d]);
    let mut ln_out = vec![0.0_f32; rows * d];
    let (t_ln, _) = best_of(3, || {
        for _ in 0..5 * BLOCKS {
            layer_norm_whisper_scalar(&x, rows, d, &w, &b, 1e-5, &mut ln_out);
        }
    });
    let mut scores = synthetic(heads * rows * rows, 5);
    let (t_softmax, _) = best_of(3, || {
        for _ in 0..BLOCKS {
            for row in scores.chunks_exact_mut(rows) {
                softmax(row);
            }
        }
    });
    let wide = synthetic(rows * 2 * d, 6);
    let mut gated = vec![0.0_f32; rows * d];
    let (t_glu, _) = best_of(3, || {
        for _ in 0..BLOCKS {
            glu_halves(&wide, rows, d, &mut gated).expect("glu");
        }
    });
    vec![
        ("silu (ffn, 48x)", t_silu),
        ("layer_norm (120x)", t_ln),
        ("softmax (heads x rows, 24x)", t_softmax),
        ("glu (24x)", t_glu),
    ]
}

/// H3: the scalar element-wise work per 15 s window.
#[test]
#[ignore = "profile: run alone on an idle machine"]
fn non_gemm_ops_per_window() {
    let rows = 188;
    eprintln!(
        "PROFILE non_gemm_ops_per_window rows={rows} (single-threaded, as the encoder calls them)"
    );
    let mut total = 0.0;
    for (name, secs) in non_gemm_seconds(rows) {
        eprintln!("{name:<30} {secs:>8.4} s");
        total += secs;
    }
    eprintln!("{:<30} {total:>8.4} s", "total");
}

/// H6: one decode step split into its parts, on real speech (the JFK fixture).
///
/// `greedy_decode` runs the prediction network on every step. After a blank the
/// token it feeds is unchanged, so those calls repeat work; this counts them.
#[test]
#[ignore = "profile: run alone on an idle machine"]
fn decode_step_split() {
    let Some(fx) = fixture() else { return };
    let kernels = threaded_backend(bench_threads());
    let audio = read_f32(&fx.ref_dir.join("parity_jfk_audio.f32"));
    let features = parakeet_log_mel(&audio).expect("mel");
    let shape = EncoderShape::default();
    let sub = subsample(
        &features,
        &fx.model.weights().subsample,
        shape.d_model,
        &kernels,
    )
    .expect("subsample");
    let frames = sub.frames;
    let mut hidden = sub.values;
    encode(
        &mut hidden,
        frames,
        shape,
        &fx.model.weights().blocks,
        &kernels,
    )
    .expect("encode");

    let w = fx.model.weights();
    let (t_decode, decoded) = best_of(3, || {
        greedy_decode(
            &hidden,
            frames,
            &w.prednet,
            &w.joint,
            TdtConfig::default(),
            &kernels,
        )
        .expect("decode")
    });
    let steps = decoded.steps.len();
    let blanks = decoded.steps.iter().filter(|s| s.token == BLANK).count();
    // Steps whose input token equals the previous step's: the prediction
    // network recomputes an output it already had.
    let repeated = decoded
        .steps
        .windows(2)
        .filter(|p| p[0].token == BLANK && p[1].prev_token == p[0].prev_token)
        .count();

    let state = PredNetState::zeros(PRED_LAYERS, PRED_HIDDEN);
    let (t_pred, (pred_out, _)) = best_of(50, || {
        prednet_step(BLANK, &w.prednet, &state, &kernels).expect("prednet")
    });
    let (t_proj, projected) = best_of(3, || {
        project_encoder(&hidden, frames, &w.joint, &kernels).expect("project")
    });
    let mut logits = vec![0.0_f32; JOINT_WIDTH];
    let (t_joint, _) = best_of(50, || {
        joint_step(
            &projected[..JOINT_HIDDEN],
            &pred_out,
            &w.joint,
            &kernels,
            &mut logits,
        )
        .expect("joint")
    });

    eprintln!(
        "PROFILE decode_step_split frames={frames} steps={steps} tokens={} blanks={blanks} repeated_prednet={repeated}",
        decoded.tokens.len()
    );
    eprintln!(
        "greedy_decode total      {:>9.4} s  ({:.3} ms/step)",
        t_decode,
        t_decode * 1e3 / steps as f64
    );
    eprintln!("prednet_step             {:>9.4} ms per call", t_pred * 1e3);
    eprintln!(
        "joint_step               {:>9.4} ms per call",
        t_joint * 1e3
    );
    eprintln!("project_encoder (once)   {:>9.4} s", t_proj);
    let modeled = steps as f64 * (t_pred + t_joint) + t_proj;
    eprintln!(
        "modeled steps*(pred+joint)+proj {modeled:.4} s = {:.0}% of measured",
        modeled / t_decode * 100.0
    );
    assert!(steps > 0 && t_decode > 0.0, "decode measured nothing");
}

/// How much of a 15 s window the stage timings, the linear shapes and the
/// element-wise ops explain. Whatever they do not explain is printed as
/// "unattributed" rather than spread across the known rows.
#[test]
#[ignore = "profile: run alone on an idle machine"]
fn window_attribution() {
    let Some(fx) = fixture() else { return };
    let threads = bench_threads();
    let kernels = threaded_backend(threads);
    let audio = read_f32(&fx.ref_dir.join("parity_long_quiet_audio.f32"));
    let window = &audio[..WINDOW_SECONDS * PARAKEET_SAMPLE_RATE_HZ as usize];

    // Uninstrumented end-to-end time: the number the attribution must explain.
    let (t_total, _) = best_of(3, || {
        fx.model
            .decode_audio(window, &kernels)
            .expect("decode_audio")
    });

    let shape = EncoderShape::default();
    let (t_mel, features) = best_of(3, || parakeet_log_mel_on(window, &kernels).expect("mel"));
    let (t_sub, sub) = best_of(3, || {
        subsample(
            &features,
            &fx.model.weights().subsample,
            shape.d_model,
            &kernels,
        )
        .expect("subsample")
    });
    let rows = sub.frames;
    let t_enc = encode_secs(&fx, &sub.values, rows, &kernels);
    let mut hidden = sub.values.clone();
    encode(
        &mut hidden,
        rows,
        shape,
        &fx.model.weights().blocks,
        &kernels,
    )
    .expect("encode");
    let w = fx.model.weights();
    let (t_dec, _) = best_of(3, || {
        greedy_decode(
            &hidden,
            rows,
            &w.prednet,
            &w.joint,
            TdtConfig::default(),
            &kernels,
        )
        .expect("decode")
    });

    let t_linears: f64 = encoder_linears(rows)
        .iter()
        .map(|s| time_linear(s, &kernels) * (s.per_block * BLOCKS) as f64)
        .sum();
    let t_elementwise: f64 = non_gemm_seconds(rows).iter().map(|(_, s)| s).sum();
    let t_enc_rest = t_enc - t_linears - t_elementwise;

    eprintln!(
        "PROFILE window_attribution {WINDOW_SECONDS}s rows={rows} threads={threads} backend={}",
        backend_mode_name()
    );
    let row = |name: &str, s: f64| eprintln!("{name:<40} {s:>8.3} s {:>6.1}%", s / t_total * 100.0);
    row("decode_audio end to end (measured)", t_total);
    row("  mel", t_mel);
    row("  subsample", t_sub);
    row("  encoder", t_enc);
    row("    linears (synthetic, same shapes)", t_linears);
    row(
        "    element-wise (silu, norms, softmax, glu)",
        t_elementwise,
    );
    row(
        "    unattributed (attention products, dw conv, transposes, alloc)",
        t_enc_rest,
    );
    row("  decode", t_dec);
    let stages = t_mel + t_sub + t_enc + t_dec;
    row("  stage sum", stages);
    row("  unattributed between stages", t_total - stages);
}
