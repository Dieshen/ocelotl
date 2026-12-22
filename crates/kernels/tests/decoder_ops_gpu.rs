//! Decoder GPU primitives against the CPU kernels.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test decoder_ops_gpu -- --ignored --nocapture`
//!
//! Limits are llama.cpp's own for a backend against its CPU
//! (`tests/test-backend-ops.cpp`, b11606): NMSE `5e-4` for a matrix product,
//! `5e-7` for a GELU, `1e-7` for everything else.

#![cfg(feature = "cubecl-wgpu")]

use ocelotl_kernels::cubecl_backend::CausalAttentionShape;
use ocelotl_kernels::q8_0::{Q8_0MatrixRef, dequantize, quantize_activations_q8_0};
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, KernelBackend, mlp};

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
        let shape = CausalAttentionShape {
            rows,
            q_heads: 8,
            kv_heads: 2,
            head_dim,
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
        gpu.attention_causal_d(&up(&q), &up(&k), &up(&v), shape, &out)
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
    // Within +-3 the curve is far from both its asymptotes; wider inputs would
    // bury an error in it under values GELU passes through.
    let mut x = data(3000, 4, 3.0);
    x.extend([0.0, -0.0, 9.99, -9.99, 10.0, -10.0, 5.0e4, -5.0e4]);
    let mut want = x.clone();
    mlp::gelu_tanh_inplace(&mut want);
    let t = gpu.upload(&x).unwrap();
    gpu.gelu_tanh_inplace_d(&t).unwrap();
    // Leave the large pass-through values out: they would swamp the NMSE.
    let got = t.to_host_owned().unwrap();
    assert_nmse("gelu_tanh", &got[..3000], &want[..3000], NMSE_GELU);
    for (g, w) in got[3000..].iter().zip(&want[3000..]) {
        assert!((g - w).abs() <= 1e-2, "gelu_tanh edge: {g} vs {w}");
    }

    let (rows, width, stride, offset) = (300, 7, 29, 20);
    let (x, table) = (data(rows * width, 5, 1.0), data(rows * stride, 6, 1.0));
    let want: Vec<f32> = (0..rows * width)
        .map(|i| x[i] * table[i / width * stride + offset + i % width] * 0.3)
        .collect();
    let (t, tt) = (gpu.upload(&x).unwrap(), gpu.upload(&table).unwrap());
    gpu.mul_columns_inplace_d(&t, rows, &tt, stride, offset)
        .unwrap();
    gpu.scale_inplace_d(&t, 0.3).unwrap();
    assert_nmse(
        "mul_columns then scale",
        &t.to_host_owned().unwrap(),
        &want,
        NMSE_DEFAULT,
    );
    assert!(
        gpu.mul_columns_inplace_d(&t, rows, &tt, stride, offset + 3)
            .is_err()
    );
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

#[test]
#[ignore = "needs a GPU"]
fn q8_0_rounding_matches_the_ggml_pinned_cpu_rounding() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // Blocks across nine decades, so steps fall on both sides of f16's normal
    // range, then a block of zeros and one of exact ties: step 1, halves.
    let mut x = Vec::new();
    for (seed, exponent) in (-6..=3).enumerate() {
        x.extend(data(32 * 400, seed as u32 + 20, 10.0_f32.powi(exponent)));
    }
    x.extend([0.0; 32]);
    x.push(127.0);
    x.extend((0..31).map(|i| i as f32 - 15.5));
    let blocks = quantize_activations_q8_0(&x);
    let want = dequantize(Q8_0MatrixRef {
        input_features: 32,
        output_features: x.len() / 32,
        data: &blocks,
    });
    let got = gpu
        .round_to_q8_0_d(&gpu.upload(&x).unwrap())
        .unwrap()
        .to_host_owned()
        .unwrap();
    // A GPU division may be 2.5 ulp off, which can carry a value lying on a
    // rounding boundary to the next step. Nothing else may differ.
    let mut moved = 0;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if g != w {
            let block = &x[i / 32 * 32..][..32];
            let step = block.iter().fold(0.0_f32, |m, v| m.max(v.abs())) / 127.0;
            let distance = (x[i] / step).fract().abs();
            assert!(
                (distance - 0.5).abs() < 1e-4 && (g - w).abs() < 1.01 * step,
                "value {i}: {} -> {g}, CPU {w}, step {step}",
                x[i]
            );
            moved += 1;
        }
    }
    println!("{moved} of {} values one step off", x.len());
    assert_eq!(
        got[x.len() - 64..],
        want[want.len() - 64..],
        "zeros and ties"
    );
    assert!(moved <= x.len() / 10_000, "{moved} values off");
    assert!(gpu.round_to_q8_0_d(&gpu.alloc(33).unwrap()).is_err());
}
