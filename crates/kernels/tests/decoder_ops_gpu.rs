//! Decoder GPU primitives against the CPU kernels.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test decoder_ops_gpu -- --ignored --nocapture`
//!
//! Limits are llama.cpp's own for a backend against its CPU
//! (`tests/test-backend-ops.cpp`, b11606): NMSE `5e-4` for a matrix product,
//! `5e-7` for a GELU, `1e-7` for everything else.

#![cfg(feature = "_gpu")]

use ocelotl_kernels::encoder::FullAttentionShape;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, DeviceTensor, KernelBackend, mlp};

const NMSE_DEFAULT: f64 = 1e-7;
const NMSE_GELU: f64 = 5e-7;

fn data(len: usize, seed: u32, amplitude: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 * 2.0 - 1.0) * amplitude
        })
        .collect()
}

fn assert_nmse(what: &str, got: &[f32], want: &[f32], limit: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    assert!(got.iter().all(|v| v.is_finite()), "{what}: not finite");
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum();
    let power: f64 = want.iter().map(|v| f64::from(*v).powi(2)).sum();
    let nmse = error / power;
    println!("{what}: NMSE {nmse:.2e} (limit {limit:.0e})");
    assert!(nmse <= limit, "{what}: NMSE {nmse:e} > {limit:e}");
}

#[test]
#[ignore = "needs a GPU"]
fn causal_attention_matches_the_cpu() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let cpu = CpuKernelBackend::scalar();
    // Rows off every tile size, windows on both sides of a tile edge, both
    // Gemma-size heads, and a window wider than the prompt.
    for (rows, head_dim, window) in [
        (77, 256, None),
        (77, 512, None),
        (77, 256, Some(16)),
        (77, 256, Some(17)),
        (77, 40, Some(1)),
        (600, 256, Some(512)),
        (20, 256, Some(512)),
    ] {
        let shape = FullAttentionShape {
            rows,
            past: 0,
            q_heads: 8,
            kv_heads: 2,
            head_dim,
            causal: true,
            window,
            scale: 1.0,
        };
        // Scores spread over several nats, so the mask and the softmax matter.
        let q = data(rows * 8 * head_dim, 1, 0.5);
        let k = data(rows * 2 * head_dim, 2, 0.5);
        let v = data(rows * 2 * head_dim, 3, 1.0);
        let mut want = vec![0.0; q.len()];
        match window {
            Some(w) => cpu
                .scaled_dot_product_attention_windowed_with_scale(
                    &q, &k, &v, rows, 8, 2, head_dim, w, 1.0, &mut want,
                )
                .unwrap(),
            None => cpu
                .scaled_dot_product_attention_with_scale(
                    &q, &k, &v, rows, 8, 2, head_dim, 1.0, &mut want,
                )
                .unwrap(),
        }
        let up = |x: &[f32]| gpu.upload(x).unwrap();
        let out = gpu.alloc(q.len()).unwrap();
        let spans = gpu.text_spans(&[rows]).unwrap();
        gpu.attention_full_d(&up(&q), &up(&k), &up(&v), &spans, shape, &out)
            .unwrap();
        let got = out.to_host_owned().unwrap();
        assert_nmse(
            &format!("attention rows={rows} head_dim={head_dim} window={window:?}"),
            &got,
            &want,
            NMSE_DEFAULT,
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn elementwise_decoder_ops_match_the_cpu() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let up = |x: &[f32]| gpu.upload(x).unwrap();
    // A GELU'd gate times some columns of a table. Within +-3 the curve is far
    // from both its asymptotes; wider inputs would bury an error in it under
    // values GELU passes through, so those are checked one by one.
    let (rows, width, stride, offset) = (300, 8, 32, 20);
    let mut x = data((rows - 1) * width, 4, 3.0);
    x.extend([0.0, -0.0, 9.99, -9.99, 10.0, -10.0, 5.0e4, -5.0e4]);
    let table = data(rows * stride, 6, 1.0);
    let mut curve = x.clone();
    mlp::gelu_tanh_inplace(&mut curve);
    let want: Vec<f32> = (0..rows * width)
        .map(|i| curve[i] * table[i / width * stride + offset + i % width])
        .collect();
    let (gate, columns) = (up(&x), up(&table));
    gpu.gelu_gate_columns_d(&gate, rows, &columns, stride, offset)
        .unwrap();
    let got = gate.to_host_owned().unwrap();
    let inside = (rows - 1) * width;
    assert_nmse("gelu gate", &got[..inside], &want[..inside], NMSE_GELU);
    for (g, w) in got[inside..].iter().zip(&want[inside..]) {
        assert!((g - w).abs() <= 1e-2, "gelu gate edge: {g} vs {w}");
    }
    for bad in [offset + 3, stride - 4] {
        let result = gpu.gelu_gate_columns_d(&gate, rows, &columns, stride, bad);
        assert!(result.is_err(), "column {bad}");
    }

    // More rows than one workgroup copies.
    let (rows, width) = (150, 12);
    let x = data(rows * width, 11, 1.0);
    for first in [0, 1, 77, rows - 1] {
        let got = gpu.rows_from_d(&up(&x), width, first).unwrap();
        assert_eq!(got.to_host_owned().unwrap(), x[first * width..], "{first}");
    }
    for (width, first) in [(width, rows), (width, usize::MAX), (10, 0), (0, 0), (16, 0)] {
        let result = gpu.rows_from_d(&up(&x), width, first);
        assert!(result.is_err(), "row {first} of {width}");
    }

    // Lengths of their own, so that a piece in another's place shows.
    let pieces = [data(3000, 1, 1.0), data(16, 2, 1.0), data(1001, 3, 1.0)];
    let tensors = pieces.each_ref().map(|piece| up(piece));
    let mut read = Vec::new();
    gpu.read_each_d(&tensors, |i, values| read.push((i, values.to_vec())))
        .unwrap();
    assert_eq!(read, pieces.into_iter().enumerate().collect::<Vec<_>>());
    gpu.read_each_d(&[], |_, _| panic!("nothing to read"))
        .unwrap();
    let host = DeviceTensor::from_host(vec![1.0]);
    assert!(gpu.read_each_d(&[host], |_, _| ()).is_err());

    let (a, b) = (data(3000, 5, 1.0), data(3000, 7, 1.0));
    let want: Vec<f32> = a.iter().zip(&b).map(|(a, b)| (a + b) * 0.3).collect();
    let sum = up(&a);
    gpu.add_scale_inplace_d(&sum, &up(&b), 0.3).unwrap();
    let got = sum.to_host_owned().unwrap();
    assert_nmse("add then scale", &got, &want, NMSE_DEFAULT);
    assert!(gpu.add_scale_inplace_d(&sum, &up(&b[1..]), 0.3).is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn rope_rejects_tables_shorter_than_the_rows_it_rotates() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, heads, head_dim) = (3, 2, 8);
    let x = gpu.upload(&data(rows * heads * head_dim, 7, 1.0)).unwrap();
    let full = gpu.upload(&vec![1.0; rows * head_dim / 2]).unwrap();
    let short = gpu.upload(&vec![1.0; rows * head_dim / 2 - 1]).unwrap();
    gpu.rope_tables_d(&x, &full, &full, head_dim, heads)
        .unwrap();
    for (cos, sin, head_dim, heads) in [
        (&short, &full, head_dim, heads),
        (&full, &short, head_dim, heads),
        // Wider heads than the tables were built for.
        (&full, &full, 2 * head_dim, 1),
        (&full, &full, head_dim, 0),
    ] {
        assert!(gpu.rope_tables_d(&x, cos, sin, head_dim, heads).is_err());
    }
}
