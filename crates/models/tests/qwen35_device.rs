//! The GPU Qwen3.5 model against the CPU one, which is held to llama.cpp by
//! `qwen35_reference.rs`.
//!
//! Each layer is fed the CPU's own input, so that an error can neither add up nor hide
//! behind another. On the real file the CPU side multiplies the packed weights in f32:
//! its usual kernels round the inputs to 8 bits as llama.cpp does, and the GPU does not.
//!
//! Needs a GPU, so ignored by default; the tests of the tiny model need no other file:
//! `cargo test --release -p ocelotl-models --features cubecl-vulkan
//! --test qwen35_device -- --ignored --nocapture --test-threads 1`

#![cfg(feature = "_gpu")]

#[path = "common/exact.rs"]
mod exact;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use exact::{ExactLinears, should_round};
use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode, CubeClKernelBackend};
use ocelotl_models::qwen::{Qwen35DeviceModel, Qwen35Model};

/// llama.cpp's limit for a backend against its CPU after a matrix product. For the real
/// file. Like the next one, chosen before the first run.
const MAX_NMSE: f64 = 5e-4;
/// The same steps, held closer: a step that is 0.2% too large. Chosen after the first run,
/// which was at most 4.4e-7 on CUDA, because the limit above did not see a 2% error in the
/// DeltaNet's decay (3.4e-5) or in the scale of attention (4.4e-4).
const MAX_CLOSE_NMSE: f64 = 4e-6;
/// The tiny model's weights are f32, and nothing rounds: the limit its CPU run has
/// against llama.cpp.
const MAX_TINY_NMSE: f64 = 1e-6;

fn nmse(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let square = |x: f64| x * x;
    let pairs = got.iter().zip(want);
    let error: f64 = pairs.map(|(g, w)| square(f64::from(g - w))).sum();
    error / want.iter().map(|w| square(f64::from(*w))).sum::<f64>()
}

fn scalar() -> CpuKernelBackend {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads).expect("a CPU backend")
}

fn tiny() -> (Qwen35Model, Qwen35DeviceModel, Vec<TokenId>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/qwen35/tiny");
    let load = || Qwen35Model::load(&dir.join("model.gguf"), Arc::new(scalar())).unwrap();
    let tokens = std::fs::read(dir.join("tokens.u32")).unwrap();
    let tokens = tokens.chunks_exact(4);
    let tokens = tokens.map(|b| TokenId(u32::from_le_bytes(b.try_into().unwrap())));
    let gpu = Qwen35DeviceModel::place(load(), CubeClKernelBackend::new_gpu(0)).unwrap();
    (load(), gpu, tokens.collect())
}

fn local_path() -> PathBuf {
    let path = std::env::var("OCELOTL_QWEN35_GGUF_PATH").expect("OCELOTL_QWEN35_GGUF_PATH");
    PathBuf::from(path)
}

/// `rows` tokens of the texts that the tokenizer is checked with: many languages, code
/// and odd characters.
fn mixed_text(rows: usize) -> Vec<TokenId> {
    let file = "../../fixtures/tokenizer/llama_tokenize_b11606_qwen35_2b_q4_k_m.json";
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(file)).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(&text).unwrap();
    let cases = fixture["cases"].as_array().unwrap().iter();
    let ids = cases.flat_map(|case| case["ids"].as_array().unwrap());
    let tokens: Vec<TokenId> = ids
        .map(|id| TokenId(id.as_u64().unwrap() as u32))
        .take(rows)
        .collect();
    assert_eq!(tokens.len(), rows);
    tokens
}

/// `a` and `b`, rows of these widths, side by side.
fn beside(a: &[f32], b: &[f32], width: usize) -> Vec<f32> {
    let pairs = a.chunks_exact(width).zip(b.chunks_exact(width));
    pairs.flat_map(|(a, b)| [a, b].concat()).collect()
}

/// Every step of every layer: name and difference. The device makes some steps in one
/// go that the CPU shows apart; those are put together here.
fn compare_layers(
    cpu: &Qwen35Model,
    gpu: &Qwen35DeviceModel,
    tokens: &[TokenId],
) -> Vec<(String, f64)> {
    let cfg = cpu.config();
    let mut inputs = Vec::new();
    let mut state = cpu.new_state();
    cpu.extend_observed(&mut state, tokens, tokens.len() - 1, &mut |name, x| {
        if name == "model.input_embed" || name.starts_with("l_out") {
            inputs.push(x.to_vec());
        }
    })
    .unwrap();
    let mut found = Vec::new();
    for (layer, input) in inputs.iter().take(cfg.layers).enumerate() {
        let mut want = BTreeMap::new();
        cpu.layer_observed(layer, &mut input.clone(), &mut |name, x| {
            let name = name.strip_suffix(&format!("-{layer}")).unwrap();
            let twice = want.insert(name.to_string(), x.to_vec());
            assert!(twice.is_none(), "two steps are called {name}");
        })
        .unwrap();
        if cfg.recurrent[layer] {
            let kept: Vec<f32> = want["gate"].iter().map(|x| x.exp()).collect();
            let rates = beside(&kept, &want["beta_sigmoid"], 1);
            want.insert("rates".to_string(), rates);
            let width = cfg.delta.key_heads * cfg.delta.width;
            let (q, k) = (&want["q_conv_predelta"], &want["k_conv_predelta"]);
            let both = beside(q, k, width);
            want.insert("queries_and_keys".to_string(), both);
        }
        let mut steps = 0;
        gpu.layer_observed(layer, input, &mut |name, x| {
            steps += 1;
            let want = &want[name];
            found.push((format!("{name}-{layer}"), nmse(&x.to_host_owned()?, want)));
            Ok(())
        })
        .unwrap();
        assert_eq!(steps, if cfg.recurrent[layer] { 12 } else { 11 });
    }
    found
}

/// Prints the worst layer of each step, and fails if any is over `limit`.
fn judge(found: &[(String, f64)], limit: f64) {
    let mut worst: BTreeMap<&str, (f64, &str)> = BTreeMap::new();
    for (name, nmse) in found {
        let (step, layer) = name.rsplit_once('-').unwrap();
        let entry = worst.entry(step).or_insert((0.0, layer));
        // Written so that NaN is the worst.
        if !matches!(nmse.partial_cmp(&entry.0), Some(order) if order.is_le()) {
            *entry = (*nmse, layer);
        }
    }
    for (step, (nmse, layer)) in worst {
        println!("{step:24} {nmse:.2e} (layer {layer})");
    }
    let over = found
        .iter()
        .filter(|(_, nmse)| nmse.is_nan() || *nmse > limit);
    let over: Vec<_> = over.collect();
    assert!(over.is_empty(), "over {limit:e}: {over:?}");
}

/// The logits of every token, the text given in pieces of these sizes.
fn in_pieces(model: &Qwen35DeviceModel, tokens: &[TokenId], sizes: &[usize]) -> Vec<f32> {
    let mut state = model.new_state(tokens.len()).unwrap();
    let (mut logits, mut rest) = (Vec::new(), tokens);
    for &size in sizes.iter().cycle() {
        let (piece, later) = rest.split_at(size.min(rest.len()));
        logits.extend(model.extend(&mut state, piece, 0).unwrap());
        rest = later;
        if rest.is_empty() {
            break;
        }
    }
    assert_eq!(state.len(), tokens.len());
    logits
}

#[test]
#[ignore = "needs a GPU"]
fn the_tiny_models_layers_match_the_cpu() {
    let (cpu, gpu, tokens) = tiny();
    // Up to 8 rows take kernels of their own.
    for rows in [tokens.len(), 5, 1] {
        println!("{rows} rows:");
        judge(&compare_layers(&cpu, &gpu, &tokens[..rows]), MAX_TINY_NMSE);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_tiny_models_logits_match_the_cpu_in_any_pieces() {
    let (cpu, gpu, tokens) = tiny();
    let want = cpu.extend(&mut cpu.new_state(), &tokens, 0).unwrap();
    for sizes in [
        &[tokens.len()][..],
        &[1],
        &[2, 1, 7, 12],
        &[tokens.len() - 1, 1],
    ] {
        let got = in_pieces(&gpu, &tokens, sizes);
        // Token by token: a wrong one could hide among forty.
        let vocab = gpu.config().vocab;
        let rows = got.chunks_exact(vocab).zip(want.chunks_exact(vocab));
        let worst = rows.map(|(got, want)| nmse(got, want)).fold(0.0, f64::max);
        println!("pieces of {sizes:?}: worst token's NMSE {worst:.2e}");
        assert!(worst <= MAX_TINY_NMSE, "pieces of {sizes:?}: {worst:e}");
    }
    let state = &mut gpu.new_state(tokens.len()).unwrap();
    let last = gpu.extend(state, &tokens, tokens.len() - 2).unwrap();
    assert_eq!(last.len(), 2 * gpu.config().vocab);
    assert!(nmse(&last, &want[want.len() - last.len()..]) <= MAX_TINY_NMSE);
}

#[test]
#[ignore = "needs a GPU"]
fn a_copied_state_goes_its_own_way() {
    let (_, gpu, tokens) = tiny();
    let whole = in_pieces(&gpu, &tokens, &[20]);
    let mut state = gpu.new_state(tokens.len()).unwrap();
    gpu.extend(&mut state, &tokens[..20], 0).unwrap();
    let mut kept = gpu.copy_state(&state).unwrap();
    assert_eq!((kept.len(), kept.capacity()), (20, tokens.len()));
    gpu.extend(&mut state, &tokens[5..20], 0).unwrap();
    // On another thread, whose own queue the steps must not take.
    let after = std::thread::scope(|scope| {
        let read = scope.spawn(|| gpu.extend(&mut kept, &tokens[20..], 0));
        read.join().unwrap().unwrap()
    });
    assert!(
        whole.ends_with(&after),
        "the copy changed with the original"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn what_the_device_model_cannot_read_is_refused() {
    let (_, gpu, tokens) = tiny();
    let context = gpu.config().context_length;
    assert!(gpu.new_state(0).is_err());
    assert!(gpu.new_state(context + 1).is_err());
    let state = &mut gpu.new_state(10).unwrap();
    assert!(gpu.extend(state, &tokens[..11], 0).is_err());
    assert!(gpu.extend(state, &[], 0).is_err());
    assert!(gpu.extend(state, &tokens[..2], 2).is_err());
    let unknown = TokenId(gpu.config().vocab as u32);
    assert!(gpu.extend(state, &[unknown], 0).is_err());
    // None of that touched it.
    assert!(state.is_empty());
    let got = gpu.extend(state, &tokens[..10], 9).unwrap();
    assert!(gpu.extend(state, &tokens[..1], 0).is_err(), "it is full");
    let fresh = &mut gpu.new_state(10).unwrap();
    assert!(gpu.extend(fresh, &tokens[..10], 9).unwrap() == got);
}

#[test]
#[ignore = "needs a GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_layers_match_the_cpu() {
    let path = local_path();
    let kernels = Arc::new(ExactLinears::new(scalar(), false));
    let cpu = Qwen35Model::load(&path, kernels.clone()).unwrap();
    let gpu = Qwen35Model::load(&path, Arc::new(scalar())).unwrap();
    let gpu = Qwen35DeviceModel::place_unrounded(gpu, CubeClKernelBackend::new_gpu(0)).unwrap();
    let found = compare_layers(&cpu, &gpu, &mixed_text(576));
    kernels.print_peaks();
    judge(&found, MAX_NMSE);
    judge(&found, MAX_CLOSE_NMSE);
}

/// As prompts run, with the CPU side rounding weights and inputs by the same rule,
/// written separately. Only the wide limit: a value on the edge between two steps may
/// go either way.
#[test]
#[ignore = "needs a GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_rounded_layers_match_the_cpu() {
    if !should_round() {
        println!("nothing is rounded on this device");
        return;
    }
    let path = local_path();
    let cpu = Arc::new(ExactLinears::new(scalar(), true));
    let cpu = Qwen35Model::load(&path, cpu).unwrap();
    let gpu = Qwen35Model::load(&path, Arc::new(scalar())).unwrap();
    let gpu = Qwen35DeviceModel::place(gpu, CubeClKernelBackend::new_gpu(0)).unwrap();
    judge(&compare_layers(&cpu, &gpu, &mixed_text(576)), MAX_NMSE);
}

#[test]
#[ignore = "needs a GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_pieces_give_the_logits_of_the_whole() {
    let model = Qwen35Model::load(&local_path(), Arc::new(scalar())).unwrap();
    let model = Qwen35DeviceModel::place_unrounded(model, CubeClKernelBackend::new_gpu(0)).unwrap();
    let tokens = mixed_text(200);
    let whole = in_pieces(&model, &tokens, &[tokens.len()]);
    for sizes in [&[1][..], &[2, 1, 7, 60]] {
        let got = in_pieces(&model, &tokens, sizes);
        let nmse = nmse(&got, &whole);
        println!("pieces of {sizes:?}: NMSE {nmse:.2e}");
        assert!(nmse <= MAX_NMSE, "pieces of {sizes:?}: {nmse:e}");
    }
}

/// Tokens a second, for `llama-bench -p 1024 -n 128`: prompts of 1,024, then written
/// tokens after one of 128. At least 60 s of steady work each: a card's first seconds
/// are its fastest. A report, not a gate.
#[test]
#[ignore = "needs an idle GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_speed() {
    const SECONDS: f64 = 60.0;
    const PROMPT: usize = 1024;
    const CONTEXT: usize = 128;
    const ROOM: usize = 512;
    let model = Qwen35Model::load(&local_path(), Arc::new(scalar())).unwrap();
    let model = Qwen35DeviceModel::place(model, CubeClKernelBackend::new_gpu(0)).unwrap();
    // Calls `work` until the time is up, and prints how fast it did its `tokens`.
    let report = |what: &str, tokens: usize, work: &mut dyn FnMut()| {
        let (started, mut calls) = (Instant::now(), Vec::new());
        while started.elapsed().as_secs_f64() < SECONDS {
            let call = Instant::now();
            work();
            calls.push(call.elapsed().as_secs_f64() * 1e3);
        }
        let speed = (tokens * calls.len()) as f64 / started.elapsed().as_secs_f64();
        calls.sort_by(f64::total_cmp);
        let at = |part: usize| calls[(calls.len() - 1) * part / 100];
        println!(
            "{what}: {speed:.1} tokens/s; ms a call: median {:.2}, 99th percentile {:.2}, slowest {:.2}",
            at(50),
            at(99),
            at(100)
        );
    };

    let prompt = mixed_text(PROMPT);
    let mut read = || {
        let state = &mut model.new_state(PROMPT).unwrap();
        model.extend(state, &prompt, PROMPT - 1).unwrap();
    };
    let started = Instant::now();
    read();
    println!("the first prompt: {:.2} s", started.elapsed().as_secs_f64());
    report("prompts of 1,024", PROMPT, &mut read);

    let mut start = model.new_state(CONTEXT + ROOM).unwrap();
    let logits = model.extend(&mut start, &prompt[..CONTEXT], CONTEXT - 1);
    let largest = |logits: Vec<f32>| {
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        TokenId(best.unwrap() as u32)
    };
    let first = largest(logits.unwrap());
    let (mut state, mut next) = (model.copy_state(&start).unwrap(), first);
    report("written tokens after 128", 1, &mut || {
        if state.len() == state.capacity() {
            (state, next) = (model.copy_state(&start).unwrap(), first);
        }
        next = largest(model.extend(&mut state, &[next], 0).unwrap());
    });
}
