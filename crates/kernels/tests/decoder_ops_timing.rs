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

/// What replaying a written token's launches as one recording can save, on our
/// own launches: a stand-in for a token, with a matrix of its own for every
/// product, so that none comes from the GPU's cache. Launched and replayed take
/// turns for `SECONDS` each, long enough for the clock to settle.
///
/// "Small" is every launch but the big products. Its replayed time is what the
/// small kernels need by themselves; only fewer of them can save that.
#[test]
#[ignore = "needs an idle GPU with 3 GB free"]
fn replayed_token_timing() {
    const LAYERS: usize = 42;
    /// Launches of a layer besides its five big products: 18 in the 24 layers
    /// with keys and values of their own, else 14, attention's two among them.
    const SMALL: usize = (24 * 18 + 18 * 14) / LAYERS;
    const SECONDS: f64 = 20.0;
    let gpu = CubeClKernelBackend::new_gpu(0);
    let ones = |n: usize| gpu.upload(&vec![0.5_f32; n]).unwrap();
    let shapes = [
        (2560, 2048),
        (2048, 2560),
        (2560, 10240),
        (2560, 10240),
        (10240, 2560),
    ];
    let place = |(k, n): (usize, usize)| {
        let packed = vec![0x11_u8; k / 256 * 144 * n];
        gpu.place_packed_linear(PackedFormat::Q4K, &packed, n, k)
            .unwrap()
    };
    let weights: Vec<Vec<_>> = (0..LAYERS)
        .map(|_| shapes.iter().map(|shape| place(*shape)).collect())
        .collect();
    let inputs = shapes.map(|(k, _)| ones(k));
    let outputs = shapes.map(|(_, n)| ones(n));
    let (hidden, scale, normed, tiny) = (ones(2560), ones(2560), ones(2560), ones(16));

    let products = |layer: usize| {
        for (i, weight) in weights[layer].iter().enumerate() {
            gpu.linear_placed_d(&inputs[i], 1, weight, None, &outputs[i])?;
        }
        Ok(())
    };
    let small =
        || (0..SMALL).try_for_each(|_| gpu.rmsnorm_rows_d(&hidden, 2560, &scale, 1e-6, &normed));
    let empty = || (0..SMALL).try_for_each(|_| gpu.scale_inplace_d(&tiny, 1.0));
    type Token<'a> = Box<dyn FnMut() -> ocelotl_core::Result<()> + 'a>;
    let tokens: [(&str, Token); 4] = [
        (
            "whole token",
            Box::new(|| (0..LAYERS).try_for_each(|layer| products(layer).and_then(|()| small()))),
        ),
        (
            "big products",
            Box::new(|| (0..LAYERS).try_for_each(products)),
        ),
        (
            "small, as norms",
            Box::new(|| (0..LAYERS).try_for_each(|_| small())),
        ),
        (
            "small, empty",
            Box::new(|| (0..LAYERS).try_for_each(|_| empty())),
        ),
    ];
    let fence = ones(16);
    let time = |run: &mut dyn FnMut() -> ocelotl_core::Result<()>| {
        let (mut queued, mut whole) = (Vec::new(), Vec::new());
        let started = Instant::now();
        while started.elapsed().as_secs_f64() < SECONDS {
            let token = Instant::now();
            run().unwrap();
            queued.push(token.elapsed().as_secs_f64() * 1e3);
            // Every token ends with a read, as writing one does.
            gpu.scale_inplace_d(&fence, 1.0).unwrap();
            fence.to_host_owned().unwrap();
            whole.push(token.elapsed().as_secs_f64() * 1e3);
        }
        [queued, whole].map(|mut times| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        })
    };
    println!(
        "{} launches: 210 big, {} small",
        210 + LAYERS * SMALL,
        LAYERS * SMALL
    );
    for (name, mut launch) in tokens {
        // SAFETY: the tensors and weights outlive this loop, all on one thread.
        let mut replay = match unsafe { gpu.record_for_timing(&mut launch) } {
            Ok(replay) => replay,
            Err(e) => panic!("{name}: {e:?}"),
        };
        for round in 1..=2 {
            let [queue, launched] = time(&mut launch);
            let [submit, replayed] = time(&mut replay);
            println!(
                "{name:16} round {round}: launched {launched:6.2} ms (queued in {queue:5.2}), \
                 replayed {replayed:6.2} ms (submitted in {submit:5.2})"
            );
        }
    }
}
