//! The Conformer encoder primitives on the GPU, against their scalar
//! references in `ocelotl_kernels::conformer` / `activation`.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test conformer_ops_gpu -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

use ocelotl_kernels::conformer::{RelPosAttentionShape, depthwise_affine_silu, relpos_attention};
use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor, KernelBackend, activation};

fn data(len: usize, seed: u32, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * amp
        })
        .collect()
}

/// Max abs difference relative to the reference's max abs value.
fn rel_err(name: &str, got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f32, |m, (g, r)| m.max((g - r).abs()));
    assert!(
        scale > 0.05,
        "{name}: reference too small to test anything ({scale})"
    );
    let rel = worst / scale;
    eprintln!("CONFORMER_OP {name}: max_abs={worst:.3e} scale={scale:.3e} rel={rel:.2e}");
    rel
}

#[test]
#[ignore = "needs a GPU"]
fn add_scaled_and_glu_match_the_host() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, half) = (188, 1024);
    let (x, y) = (data(rows * half, 1, 2.0), data(rows * half, 2, 2.0));
    let xd = gpu.upload(&x).unwrap();
    gpu.add_scaled_inplace_d(&xd, &gpu.upload(&y).unwrap(), 0.5)
        .unwrap();
    let mut want = x.clone();
    activation::add_scaled_inplace(&mut want, &y, 0.5).unwrap();
    assert!(rel_err("add_scaled", &xd.to_host_owned().unwrap(), &want) <= 1e-6);

    let wide = data(rows * 2 * half, 3, 6.0);
    let out = gpu.alloc(rows * half).unwrap();
    gpu.glu_d(&gpu.upload(&wide).unwrap(), rows, half, &out)
        .unwrap();
    let mut want = vec![0.0; rows * half];
    activation::glu_halves(&wide, rows, half, &mut want).unwrap();
    assert!(rel_err("glu", &out.to_host_owned().unwrap(), &want) <= 1e-6);
}

#[test]
#[ignore = "needs a GPU"]
fn depthwise_affine_silu_matches_the_reference() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (channels, kernel) = (1024, 9);
    for time in [1, 25, 188, 375] {
        let x = data(time * channels, 4 + time as u32, 3.0);
        let w = data(channels * kernel, 5, 0.5);
        let (scale, shift) = (data(channels, 6, 2.0), data(channels, 7, 1.0));
        let out = gpu.alloc(time * channels).unwrap();
        let up = |v: &[f32]| gpu.upload(v).unwrap();
        gpu.depthwise_affine_silu_d(
            &up(&x),
            time,
            channels,
            &up(&w),
            kernel,
            &up(&scale),
            &up(&shift),
            &out,
        )
        .unwrap();
        let mut want = vec![0.0; time * channels];
        depthwise_affine_silu(&x, time, channels, &w, kernel, &scale, &shift, &mut want).unwrap();
        assert!(
            rel_err(
                &format!("depthwise t={time}"),
                &out.to_host_owned().unwrap(),
                &want
            ) <= 1e-5
        );
    }
}

fn attention_case(
    gpu: &CubeClKernelBackend,
    shape: RelPosAttentionShape,
    host_operands: bool,
) -> f32 {
    let (rows, d, pr) = (shape.rows, shape.d_model(), shape.pos_rows());
    let seed = rows as u32 * 31 + shape.head_dim as u32;
    let q = data(rows * d, seed, 1.5);
    let k = data(rows * d, seed + 1, 1.5);
    let v = data(rows * d, seed + 2, 1.0);
    let p = data(pr * d, seed + 3, 1.5);
    let (bu, bv) = (data(d, seed + 4, 0.5), data(d, seed + 5, 0.5));
    let place = |x: &[f32]| {
        if host_operands {
            DeviceTensor::from_host(x.to_vec())
        } else {
            gpu.upload(x).unwrap()
        }
    };
    let out = if host_operands {
        DeviceTensor::host_zeros(rows * d)
    } else {
        gpu.alloc(rows * d).unwrap()
    };
    gpu.relpos_attention_d(
        &place(&q),
        &place(&k),
        &place(&v),
        &place(&p),
        &place(&bu),
        &place(&bv),
        shape,
        &out,
    )
    .unwrap();
    let mut want = vec![0.0; rows * d];
    relpos_attention(&q, &k, &v, &p, &bu, &bv, shape, &mut want).unwrap();
    rel_err(
        &format!(
            "relpos rows={} hd={} host={host_operands}",
            rows, shape.head_dim
        ),
        &out.to_host_owned().unwrap(),
        &want,
    )
}

#[test]
#[ignore = "needs a GPU"]
fn relpos_attention_matches_the_reference_at_parakeet_shapes() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    for rows in [1, 25, 188, 375] {
        let shape = RelPosAttentionShape {
            rows,
            heads: 8,
            head_dim: 128,
            scale: 1.0 / 128f32.sqrt(),
        };
        assert!(attention_case(&gpu, shape, false) <= 1e-5, "rows={rows}");
    }
    // A head width that is not a multiple of the 32-wide slices the scores
    // kernel stages, so its zero padding runs.
    let shape = RelPosAttentionShape {
        rows: 40,
        heads: 3,
        head_dim: 48,
        scale: 1.0 / 48f32.sqrt(),
    };
    assert!(attention_case(&gpu, shape, false) <= 1e-5, "head_dim=48");
}

#[test]
#[ignore = "needs a GPU"]
fn relpos_attention_falls_back_to_the_host_when_it_cannot_launch() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // Wider than the kernel's shared memory: must still be right.
    let wide = RelPosAttentionShape {
        rows: 5,
        heads: 2,
        head_dim: 272,
        scale: 0.06,
    };
    assert_eq!(
        attention_case(&gpu, wide, false),
        0.0,
        "fallback is the reference itself"
    );
    // Host-resident operands take the same path.
    let small = RelPosAttentionShape {
        rows: 9,
        heads: 2,
        head_dim: 16,
        scale: 0.25,
    };
    assert_eq!(attention_case(&gpu, small, true), 0.0);
}

#[test]
#[ignore = "needs a GPU"]
fn layer_norm_matches_the_reference_at_encoder_shapes() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // Parakeet's 15 s window, a Whisper encoder width, a width not a multiple
    // of the cube, and a single short row.
    for (rows, hidden) in [(188, 1024), (1500, 384), (7, 1000), (1, 3)] {
        // An offset, so a mean that is wrong (or missing) moves every output.
        let x: Vec<f32> = data(rows * hidden, 20 + rows as u32, 3.0)
            .iter()
            .map(|v| v + 5.0)
            .collect();
        let (w, b) = (data(hidden, 21, 1.0), data(hidden, 22, 0.5));
        let up = |v: &[f32]| gpu.upload(v).unwrap();
        let out = gpu.alloc(rows * hidden).unwrap();
        gpu.layer_norm_d(&up(&x), rows, hidden, &up(&w), &up(&b), 1e-5, &out)
            .unwrap();
        let mut want = vec![0.0; rows * hidden];
        ocelotl_kernels::layer_norm_whisper_scalar(&x, rows, hidden, &w, &b, 1e-5, &mut want);
        // Same two-pass math in another summation order over at most 1024
        // values: well inside 1e-5 of scale.
        let name = format!("layer_norm {rows}x{hidden}");
        assert!(rel_err(&name, &out.to_host_owned().unwrap(), &want) <= 1e-5);
    }
}
