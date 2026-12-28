//! Wall-clock cost of the GPU decoder operations at Gemma4 E4B's shapes. A
//! report, not a gate: `cargo test --release -p ocelotl-kernels --features
//! cubecl-vulkan --test decoder_ops_timing -- --ignored --nocapture`
//!
//! CubeCL's own profiler syncs around every kernel; this queues many and syncs
//! once, as a model pass does.

#![cfg(feature = "_gpu")]

use std::time::Instant;

use ocelotl_kernels::cubecl_backend::PackedFormat;
use ocelotl_kernels::encoder::FullAttentionShape;
use ocelotl_kernels::{CubeClKernelBackend, KernelBackend, LinearWeight};

const ROWS: usize = 1024;

/// Milliseconds per call: the slope between a short and a long queue, median
/// of five, so the sync and readback cancel.
fn per_call(gpu: &CubeClKernelBackend, name: &str, call: impl FnMut()) -> f64 {
    slope(gpu, name, (20, 60), call)
}

fn slope(
    gpu: &CubeClKernelBackend,
    name: &str,
    (few, many): (usize, usize),
    mut call: impl FnMut(),
) -> f64 {
    let fence = gpu.upload(&[1.0; 16]).unwrap();
    let mut queue = |calls: usize| {
        let started = Instant::now();
        for _ in 0..calls {
            call();
        }
        gpu.scale_inplace_d(&fence, 1.0).unwrap();
        fence.to_host_owned().unwrap();
        started.elapsed().as_secs_f64() * 1e3
    };
    queue(few);
    let mut slopes: Vec<f64> = (0..5)
        .map(|_| (queue(many) - queue(few)) / (many - few) as f64)
        .collect();
    slopes.sort_by(f64::total_cmp);
    println!(
        "{name:34} {:8.4} ms  ({:.4} to {:.4})",
        slopes[2], slopes[0], slopes[4]
    );
    slopes[2]
}

#[test]
#[ignore = "needs an idle GPU"]
fn decoder_ops_timing() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let ones = |n: usize| gpu.upload(&vec![0.5_f32; n]).unwrap();
    for (k, n) in [(2560, 10240), (10240, 2560), (2560, 2048), (2560, 512)] {
        let (x, out) = (ones(ROWS * k), gpu.alloc(ROWS * n).unwrap());
        let packed = vec![0x11_u8; k / 256 * 144 * n];
        let packed = gpu
            .place_packed_linear(PackedFormat::Q4K, &packed, n, k)
            .unwrap();
        let both = per_call(&gpu, &format!("Q4_K unpack + product {k}->{n}"), || {
            gpu.linear_placed_d(&x, ROWS, &packed, None, &out).unwrap()
        });
        let dense = gpu
            .place_linear(&LinearWeight::F32(vec![0.5; k * n]), n, k)
            .unwrap();
        per_call(&gpu, &format!("dense {} {k}->{n}", dense.kind()), || {
            gpu.linear_placed_d(&x, ROWS, &dense, None, &out).unwrap()
        });
        println!(
            "{:34} {:7.2} T multiply-adds/s",
            "",
            (ROWS * k * n) as f64 / both / 1e9
        );
    }
    let (x, w, out) = (ones(ROWS * 2560), ones(2560), ones(ROWS * 2560));
    per_call(&gpu, "RMS norm 2560", || {
        gpu.rmsnorm_rows_d(&x, 2560, &w, 1e-6, &out).unwrap()
    });
    for (head_dim, window) in [(256, Some(512)), (512, None)] {
        let (q, k) = (ones(ROWS * 8 * head_dim), ones(ROWS * 2 * head_dim));
        let out = ones(ROWS * 8 * head_dim);
        let spans = gpu.text_spans(&[ROWS]).unwrap();
        let shape = FullAttentionShape {
            rows: ROWS,
            past: 0,
            q_heads: 8,
            kv_heads: 2,
            head_dim,
            causal: true,
            window,
            scale: 1.0,
        };
        per_call(
            &gpu,
            &format!("attention, head {head_dim}, {window:?}"),
            || {
                gpu.attention_full_d(&q, &k, &k, &spans, shape, &out)
                    .unwrap()
            },
        );
    }
}

/// The same operations for one written token. The first line is a launch with
/// next to nothing to compute: an operation that costs about as much is waiting
/// for launches, and one that costs far more is keeping the GPU busy.
///
/// Every call reads the same matrix, which a large GPU cache may hold, so the GB/s
/// are at best what a token gets from matrices it reads once.
#[test]
#[ignore = "needs an idle GPU"]
fn written_token_ops_timing() {
    const PAST: usize = 1023;
    let gpu = CubeClKernelBackend::new_gpu(0);
    let ones = |n: usize| gpu.upload(&vec![0.5_f32; n]).unwrap();
    let report = |name: &str, call: &mut dyn FnMut()| slope(&gpu, name, (200, 1000), call);

    let tiny = ones(16);
    report("launch, 16 values", &mut || {
        gpu.scale_inplace_d(&tiny, 1.0).unwrap()
    });
    for (k, n) in [
        (2560, 10240),
        (10240, 2560),
        (2560, 2048),
        (2048, 2560),
        (2560, 512),
    ] {
        let (x, out) = (ones(k), gpu.alloc(n).unwrap());
        let packed = vec![0x11_u8; k / 256 * 144 * n];
        let packed = gpu
            .place_packed_linear(PackedFormat::Q4K, &packed, n, k)
            .unwrap();
        let ms = report(&format!("Q4_K, one row {k}->{n}"), &mut || {
            gpu.linear_placed_d(&x, 1, &packed, None, &out).unwrap()
        });
        let bytes = k / 256 * 144 * n;
        println!("{:34} {:8.1} GB/s of weights", "", bytes as f64 / ms / 1e6);
    }
    let (x, w, out) = (ones(2560), ones(2560), ones(2560));
    report("RMS norm 2560", &mut || {
        gpu.rmsnorm_rows_d(&x, 2560, &w, 1e-6, &out).unwrap()
    });
    for (head_dim, window) in [(256, Some(512)), (512, None)] {
        let q = ones(8 * head_dim);
        let k = ones((PAST + 1) * 2 * head_dim);
        let out = ones(8 * head_dim);
        let spans = gpu.text_spans_after(1, PAST).unwrap();
        let shape = FullAttentionShape {
            rows: 1,
            past: PAST,
            q_heads: 8,
            kv_heads: 2,
            head_dim,
            causal: true,
            window,
            scale: 1.0,
        };
        report(
            &format!("attention, head {head_dim}, {window:?}"),
            &mut || {
                gpu.attention_full_d(&q, &k, &k, &spans, shape, &out)
                    .unwrap()
            },
        );
    }
}

/// What keeps a replayed token slower than its kernels: a stand-in for one, with
/// a matrix of its own for every product, then with the output matrix and its
/// read back, and then with time in which the GPU waits for the host. Read the
/// card's power limit and clock beside it: a laptop's may depend on that wait.
#[test]
#[ignore = "needs an idle GPU with 3.5 GB free"]
fn waiting_for_the_host_timing() {
    const LAYERS: usize = 42;
    const SMALL: usize = 16;
    const SECONDS: f64 = 20.0;
    const VOCAB: usize = 262_144;
    const PARTS: usize = 8;
    let gpu = CubeClKernelBackend::new_gpu(0);
    let ones = |n: usize| gpu.upload(&vec![0.5_f32; n]).unwrap();
    let place = |format, block_bytes: usize, k: usize, n: usize| {
        let packed = vec![0x11_u8; k / 256 * block_bytes * n];
        gpu.place_packed_linear(format, &packed, n, k).unwrap()
    };
    // As in the Q4_K_M file, whose 10,240 to 2,560 matrices are Q6_K.
    let shapes = [
        (PackedFormat::Q4K, 144, 2560, 2048),
        (PackedFormat::Q4K, 144, 2048, 2560),
        (PackedFormat::Q4K, 144, 2560, 10240),
        (PackedFormat::Q4K, 144, 2560, 10240),
        (PackedFormat::Q6K, 210, 10240, 2560),
    ];
    let layers: Vec<Vec<_>> = (0..LAYERS)
        .map(|_| shapes.iter().map(|s| place(s.0, s.1, s.2, s.3)).collect())
        .collect();
    let inputs = shapes.map(|s| ones(s.2));
    let output_matrix: Vec<_> = (0..PARTS)
        .map(|_| place(PackedFormat::Q4K, 144, 2560, VOCAB / PARTS))
        .collect();
    let (hidden, scale) = (ones(2560), ones(2560));

    // The tensors a token ends with: one small one, or the logits.
    let token = |logits: bool| {
        let small = gpu.alloc(2560)?;
        for weights in &layers {
            for (x, weight) in inputs.iter().zip(weights) {
                let out = gpu.alloc(weight.out_features())?;
                gpu.linear_placed_d(x, 1, weight, None, &out)?;
            }
            for _ in 0..SMALL {
                gpu.rmsnorm_rows_d(&hidden, 2560, &scale, 1e-6, &small)?;
            }
        }
        if !logits {
            return Ok(vec![small]);
        }
        output_matrix
            .iter()
            .map(|part| {
                let out = gpu.alloc(part.out_features())?;
                gpu.linear_placed_d(&hidden, 1, part, None, &out)?;
                Ok(out)
            })
            .collect::<ocelotl_core::Result<Vec<_>>>()
    };
    let recorded = [false, true].map(|logits| gpu.record(|| token(logits)).unwrap());
    for round in 1..=2 {
        for (name, (recording, made)) in ["layers", "with logits"].iter().zip(&recorded) {
            for wait in [0.0, 1.5] {
                let mut times = Vec::new();
                let started = Instant::now();
                while started.elapsed().as_secs_f64() < SECONDS {
                    let token = Instant::now();
                    recording.replay().unwrap();
                    gpu.read_each_d(made, |_, values| assert!(values[0].is_finite()))
                        .unwrap();
                    // Busy, as the host is with the logits and the next inputs.
                    let read = Instant::now();
                    while read.elapsed().as_secs_f64() * 1e3 < wait {
                        std::hint::spin_loop();
                    }
                    times.push(token.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(f64::total_cmp);
                let median = times[times.len() / 2];
                println!(
                    "round {round}, {name:11}, host {wait:.1} ms: {median:6.2} ms a token, {:6.2} \
                     without the host's",
                    median - wait
                );
            }
        }
    }
}
