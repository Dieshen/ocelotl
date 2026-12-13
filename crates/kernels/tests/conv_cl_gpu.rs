//! The channel-last strided convolutions and ReLU on the GPU, against their
//! scalar references in `ocelotl_kernels::conv_cl` / `activation`.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test conv_cl_gpu -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

use ocelotl_kernels::conv_cl::{Conv2dGeometry, conv2d_single_channel_cl, depthwise_conv2d_cl};
use ocelotl_kernels::{CubeClKernelBackend, KernelBackend, activation};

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
    assert!(scale > 0.05, "{name}: reference too small ({scale})");
    let rel = worst / scale;
    eprintln!("CONV_CL {name}: max_abs={worst:.3e} scale={scale:.3e} rel={rel:.2e}");
    rel
}

fn geom(in_h: usize, in_w: usize) -> Conv2dGeometry {
    Conv2dGeometry {
        in_h,
        in_w,
        kernel: 3,
        stride: 2,
        pad: 1,
    }
}

/// Same taps in the same order as the reference, f32 throughout: the only
/// difference allowed is FMA contraction, a few ulps of the largest term.
const TOL: f32 = 1e-6;

#[test]
#[ignore = "needs a GPU"]
fn single_channel_conv_matches_the_reference() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let c = 256;
    // Parakeet's first stage on a 15 s window (1501 frames x 128 mel), read
    // through transposed strides as the subsampler does, plus odd small sizes.
    for (frames, mel) in [(1501, 128), (7, 5), (76, 128)] {
        let g = geom(frames, mel);
        let x = data(mel * frames, frames as u32, 3.0); // [mel][frame]
        let (w, b) = (data(c * 9, 2, 0.5), data(c, 3, 0.5));
        let n = g.out_h() * g.out_w() * c;
        for relu in [false, true] {
            let out = gpu.alloc(n).unwrap();
            let up = |v: &[f32]| gpu.upload(v).unwrap();
            gpu.conv2d_single_channel_cl_d(&up(&x), 1, frames, g, c, &up(&w), &up(&b), relu, &out)
                .unwrap();
            let mut want = vec![0.0; n];
            conv2d_single_channel_cl(&x, 1, frames, g, c, &w, &b, relu, &mut want).unwrap();
            let name = format!("conv0 {frames}x{mel} relu={relu}");
            assert!(rel_err(&name, &out.to_host_owned().unwrap(), &want) <= TOL);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn depthwise_conv_matches_the_reference() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let c = 256;
    for (h, w) in [(751, 64), (376, 32), (3, 3)] {
        let g = geom(h, w);
        let x = data(h * w * c, h as u32, 3.0);
        let (wt, b) = (data(c * 9, 5, 0.5), data(c, 6, 0.5));
        let n = g.out_h() * g.out_w() * c;
        let out = gpu.alloc(n).unwrap();
        let up = |v: &[f32]| gpu.upload(v).unwrap();
        gpu.depthwise_conv2d_cl_d(&up(&x), g, c, &up(&wt), &up(&b), &out)
            .unwrap();
        let mut want = vec![0.0; n];
        depthwise_conv2d_cl(&x, g, c, &wt, &b, &mut want).unwrap();
        assert!(rel_err(&format!("dw {h}x{w}"), &out.to_host_owned().unwrap(), &want) <= TOL);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn relu_matches_the_host() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let x = data(12_345, 9, 4.0);
    let d = gpu.upload(&x).unwrap();
    gpu.relu_inplace_d(&d).unwrap();
    let mut want = x.clone();
    activation::relu_inplace(&mut want);
    assert_eq!(d.to_host_owned().unwrap(), want);
}
