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
