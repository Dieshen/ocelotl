//! Q8_0 against f32 `linear_out_by_in` at the Parakeet shapes that matter.
//!
//! Decode is a GEMV per step and is bound by weight bytes (~47 MB of f32 per
//! step against a 36 MB L3 on the machine it was measured on), so the Q8_0
//! weights (3.8x fewer bytes) should help most there. The encoder's 188-row
//! GEMMs are closer to compute-bound, so the gain there is the open question.
//!
//! Run: `cargo test --release -p ocelotl-kernels --test q8_0_bench -- --ignored --nocapture --test-threads=1`

use std::time::Instant;

use ocelotl_kernels::{
    CpuKernelBackend, CpuKernelMode, KernelBackend, Q8_0_BLOCK_BYTES, Q8_0Activations,
    Q8_0MatrixRef, QK8_0,
};

fn values(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn q8_0(out_f: usize, in_f: usize) -> Vec<u8> {
    let qs = values(out_f * in_f, 3);
    let mut data = Vec::with_capacity(out_f * in_f / QK8_0 * Q8_0_BLOCK_BYTES);
    for block in qs.chunks_exact(QK8_0) {
        data.extend(half::f16::from_f32(0.02).to_le_bytes());
        data.extend(block.iter().map(|v| ((v * 254.0) as i8) as u8));
    }
    data
}

fn best<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    f();
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "benchmark: run alone on an idle machine"]
fn q8_0_versus_f32_at_parakeet_shapes() {
    let Ok(_) = CpuKernelBackend::with_mode(CpuKernelMode::Avx2) else {
        eprintln!("skipping: no AVX2");
        return;
    };
    eprintln!(
        "{:<26} {:>7} {:>10} {:>10} {:>7}",
        "shape", "threads", "f32_us", "q8_0_us", "speedup"
    );
    for (label, rows, inp, outp) in [
        ("decode lstm gates", 1usize, 640usize, 2560usize),
        ("decode joint head", 1, 640, 8198),
        ("encoder ffn up (15 s)", 188, 1024, 4096),
    ] {
        let x = values(rows * inp, 1);
        let w = values(outp * inp, 2);
        let data = q8_0(outp, inp);
        let m = Q8_0MatrixRef {
            input_features: inp,
            output_features: outp,
            data: &data,
        };
        let mut out = vec![0.0; rows * outp];
        for threads in [4usize, 32] {
            let k = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads)
                .expect("backend");
            let reps = if rows == 1 { 200 } else { 10 };
            let f = best(reps, || {
                k.linear_out_by_in(&x, rows, inp, &w, outp, None, &mut out)
                    .unwrap()
            });
            let q = best(reps, || {
                k.linear_q8_0(&x, rows, m, Q8_0Activations::F32, None, &mut out)
                    .unwrap()
            });
            eprintln!(
                "{label:<26} {threads:>7} {:>10.1} {:>10.1} {:>6.2}x",
                f * 1e6,
                q * 1e6,
                f / q
            );
        }
    }
}

/// One decode step's GEMVs with each matrix distinct, so ~47 MB of f32 weights
/// stream per step the way real decode does (a hot-cache microbench of one
/// matrix hides exactly the cost Q8_0 is meant to remove).
#[test]
#[ignore = "benchmark: run alone on an idle machine"]
fn q8_0_versus_f32_decode_step_cold_weights() {
    let Ok(_) = CpuKernelBackend::with_mode(CpuKernelMode::Avx2) else {
        return;
    };
    // (in, out) per GEMV of one emitting step: 2 LSTM layers x (ih, hh), the
    // joint's prediction projection, and the joint head.
    let shapes = [
        (640usize, 2560usize),
        (640, 2560),
        (640, 2560),
        (640, 2560),
        (640, 640),
        (640, 8198),
    ];
    let x = values(640, 1);
    let f32_w: Vec<Vec<f32>> = shapes
        .iter()
        .enumerate()
        .map(|(i, (i_, o))| values(i_ * o, 10 + i as u64))
        .collect();
    let q8_w: Vec<Vec<u8>> = shapes.iter().map(|(i_, o)| q8_0(*o, *i_)).collect();
    let mb_f32: f64 = shapes.iter().map(|(i, o)| (i * o * 4) as f64).sum::<f64>() / 1e6;
    let mb_q8: f64 = q8_w.iter().map(|d| d.len() as f64).sum::<f64>() / 1e6;
    eprintln!("decode step weights: f32 {mb_f32:.1} MB, q8_0 {mb_q8:.1} MB");
    for threads in [1usize, 4, 8, 32] {
        let k = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads.max(1))
            .expect("backend");
        let mut f32_out = vec![0.0_f32; 8198];
        let mut step_f32 = || {
            for ((i_, o), w) in shapes.iter().zip(&f32_w) {
                k.linear_out_by_in(&x, 1, *i_, w, *o, None, &mut f32_out[..*o])
                    .unwrap();
            }
        };
        let mut q8_out = vec![0.0_f32; 8198];
        let mut step_q8 = || {
            for ((i_, o), d) in shapes.iter().zip(&q8_w) {
                let m = Q8_0MatrixRef {
                    input_features: *i_,
                    output_features: *o,
                    data: d,
                };
                k.linear_q8_0(&x, 1, m, Q8_0Activations::F32, None, &mut q8_out[..*o])
                    .unwrap();
            }
        };
        let (mut f, mut q) = (0.0, 0.0);
        for _ in 0..3 {
            f = best(20, &mut step_f32);
            q = best(20, &mut step_q8);
        }
        eprintln!(
            "decode step threads={threads:>2}  f32 {:>7.1} us  q8_0 {:>7.1} us  {:.2}x",
            f * 1e6,
            q * 1e6,
            f / q
        );
    }
}

/// Q8_0 time per row count at an encoder shape, next to f32. Run once as is and
/// once with `Q8_0_DEQUANTIZE_MIN_ROWS` set past 16 to see the direct path: the
/// threshold belongs where the two lines cross.
#[test]
#[ignore = "benchmark: run alone on an idle machine"]
fn q8_0_rows_crossover() {
    let Ok(k) = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, 8) else {
        return;
    };
    let (inp, outp) = (1024usize, 4096usize);
    let w = values(outp * inp, 2);
    let data = q8_0(outp, inp);
    let m = Q8_0MatrixRef {
        input_features: inp,
        output_features: outp,
        data: &data,
    };
    for rows in [1usize, 2, 3, 4, 8, 16, 32, 64, 188] {
        let x = values(rows * inp, 1);
        let mut out = vec![0.0; rows * outp];
        let f = best(50, || {
            k.linear_out_by_in(&x, rows, inp, &w, outp, None, &mut out)
                .unwrap()
        });
        let q = best(50, || {
            k.linear_q8_0(&x, rows, m, Q8_0Activations::F32, None, &mut out)
                .unwrap()
        });
        eprintln!(
            "crossover rows={rows:>2}  f32 {:>8.1} us  q8_0 {:>8.1} us",
            f * 1e6,
            q * 1e6
        );
    }
}
