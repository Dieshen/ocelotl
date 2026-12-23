//! `cubecl_backend::encoder_ops` against the CPU kernels, and their timing.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test encoder_ops_gpu -- --ignored --nocapture --test-threads 1`

#![cfg(feature = "cubecl-wgpu")]

use std::time::Instant;

use ocelotl_kernels::encoder::FullAttentionShape;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, KernelBackend};

fn data(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 4.0
        })
        .collect()
}

/// Normalized mean squared error, held to llama.cpp's limit for a backend
/// against its CPU on everything but a matrix product, `1e-7`.
fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let sq = |v: f64| v * v;
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| sq(f64::from(a - b)))
        .sum();
    let nmse = error / want.iter().map(|v| sq(f64::from(*v))).sum::<f64>();
    assert!(nmse < 1e-7, "{what}: NMSE {nmse:e}");
}

#[test]
#[ignore = "needs a GPU"]
fn rmsnorm_rows_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    // Narrower than the workgroup, off its multiples, and more rows than one
    // dispatch axis holds.
    for (rows, hidden) in [(1, 640), (3, 40), (129, 1023), (512, 256), (70_000, 8)] {
        let (x, w) = (data(rows * hidden, 1), data(hidden, 2));
        let mut want = vec![0.0; x.len()];
        cpu.rmsnorm(&x, rows, hidden, &w, 1e-6, &mut want).unwrap();
        let out = gpu.alloc(x.len()).unwrap();
        let (x, w) = (gpu.upload(&x).unwrap(), gpu.upload(&w).unwrap());
        gpu.rmsnorm_rows_d(&x, hidden, &w, 1e-6, &out).unwrap();
        let got = out.to_host_owned().unwrap();
        assert_close(&format!("rmsnorm {rows}x{hidden}"), &got, &want);
        assert!(gpu.rmsnorm_rows_d(&x, hidden + 1, &w, 1e-6, &out).is_err());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn linear_rows_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    // Rows, outputs and the inner dimension each on and off their tile.
    for (rows, inp, out) in [(1, 4, 1), (64, 640, 64), (77, 644, 131), (130, 36, 257)] {
        let (x, w) = (data(rows * inp, 3), data(out * inp, 4));
        let mut want = vec![0.0; rows * out];
        cpu.linear_out_by_in(&x, rows, inp, &w, out, None, &mut want)
            .unwrap();
        let o = gpu.alloc(rows * out).unwrap();
        let (x, w) = (gpu.upload(&x).unwrap(), gpu.upload(&w).unwrap());
        gpu.linear_rows_d(&x, inp, &w, out, &o).unwrap();
        let got = o.to_host_owned().unwrap();
        assert_close(&format!("linear {rows}x{inp}->{out}"), &got, &want);
        assert!(gpu.linear_rows_d(&x, inp + 1, &w, out, &o).is_err());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn attention_full_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    // Rows on and off the block and the stage, shared and unshared heads, a
    // head wider than one workgroup's block of vectors.
    for (rows, q_heads, kv_heads, head_dim) in [
        (1, 4, 1, 256),
        (3, 2, 2, 12),
        (64, 3, 3, 256),
        (77, 16, 8, 128),
        (139, 4, 1, 256),
        (70, 2, 1, 516),
    ] {
        for causal in [true, false] {
            let shape = FullAttentionShape {
                rows,
                q_heads,
                kv_heads,
                head_dim,
                causal,
                scale: 1.0 / (head_dim as f32).sqrt(),
            };
            let q = data(rows * q_heads * head_dim, 9);
            let k = data(rows * kv_heads * head_dim, 10);
            let v = data(rows * kv_heads * head_dim, 11);
            let mut want = vec![0.0; q.len()];
            cpu.attention_full(&q, &k, &v, shape, &mut want).unwrap();
            let out = gpu.alloc(q.len()).unwrap();
            let up = |x: &[f32]| gpu.upload(x).unwrap();
            let (q, k, v) = (up(&q), up(&k), up(&v));
            gpu.attention_full_d(&q, &k, &v, shape, &out).unwrap();
            assert_close(&format!("{shape:?}"), &out.to_host_owned().unwrap(), &want);
            let odd = FullAttentionShape {
                rows: rows + 1,
                ..shape
            };
            assert!(gpu.attention_full_d(&q, &k, &v, odd, &out).is_err());
        }
    }
}

/// Queued microseconds per call at Harrier 270m's shapes.
#[test]
#[ignore = "needs a GPU; timing"]
fn encoder_op_timing() {
    const N: usize = 200;
    let gpu = CubeClKernelBackend::new_gpu(0);
    let time = |what: &str, out: &ocelotl_kernels::DeviceTensor, op: &dyn Fn()| {
        op();
        out.to_host_owned().unwrap();
        let start = Instant::now();
        (0..N).for_each(|_| op());
        out.to_host_owned().unwrap();
        let us = start.elapsed().as_secs_f64() * 1e6 / N as f64;
        println!("{what:32} {us:7.1} us");
    };
    for rows in [16, 128, 1024] {
        for (inp, out) in [(640, 2048), (2048, 640), (640, 1024), (640, 256)] {
            let x = gpu.upload(&data(rows * inp, 5)).unwrap();
            let w = gpu.upload(&data(out * inp, 6)).unwrap();
            let o = gpu.alloc(rows * out).unwrap();
            let shape = format!("{rows}x{inp}->{out}");
            time(&format!("linear_d {shape}"), &o, &|| {
                gpu.linear_d(&x, rows, inp, &w, out, None, &o).unwrap()
            });
            time(&format!("linear_rows_d {shape}"), &o, &|| {
                gpu.linear_rows_d(&x, inp, &w, out, &o).unwrap()
            });
        }
        let x = gpu.upload(&data(rows * 640, 7)).unwrap();
        let w = gpu.upload(&data(640, 8)).unwrap();
        let o = gpu.alloc(rows * 640).unwrap();
        time(&format!("rmsnorm_d {rows}x640"), &o, &|| {
            gpu.rmsnorm_d(&x, rows, 640, &w, 1e-6, &o).unwrap()
        });
        time(&format!("rmsnorm_rows_d {rows}x640"), &o, &|| {
            gpu.rmsnorm_rows_d(&x, 640, &w, 1e-6, &o).unwrap()
        });
    }
}
