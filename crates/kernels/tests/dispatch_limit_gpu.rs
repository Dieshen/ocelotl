//! Operations that need more workgroups than one axis of a dispatch takes.
//!
//! WebGPU stops at 65,535, on Vulkan too. CubeCL reports a larger count on a
//! thread of its own, so the operation returned `Ok` and left its output unset.
//! An operation must give the right answer there or an error.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test dispatch_limit_gpu -- --ignored --nocapture --test-threads 1`

#![cfg(feature = "_gpu")]

use ocelotl_kernels::conv_cl::{Conv2dGeometry, conv2d_single_channel_cl};
use ocelotl_kernels::{
    CpuKernelBackend, CubeClKernelBackend, DeviceTensor, KernelBackend, LinearWeight, activation,
    conformer,
};

/// One workgroup of 256 threads more than an axis takes.
const OVER: usize = 65_536 * 256;

/// Values that differ from one workgroup to the next, so one that is skipped or
/// run twice shows.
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

fn assert_close(name: &str, got: &DeviceTensor, want: &[f32], tolerance: f32) {
    let got = got.to_host_owned().unwrap();
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.05, "{name}: reference too small ({scale})");
    // A NaN loses every comparison below, so it would pass for no difference.
    let finite = got.iter().all(|v| v.is_finite());
    assert!(finite, "{name}: some values are not numbers");
    let (at, worst) = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .enumerate()
        .fold((0, 0.0_f32), |m, v| if v.1 > m.1 { v } else { m });
    eprintln!("DISPATCH_LIMIT {name}: max_abs={worst:.3e} scale={scale:.3e} at {at}");
    assert!(worst <= tolerance * scale, "{name}: {worst} off at {at}");
}

/// Parakeet's first convolution, one mel frame each side of the limit: 2,047
/// frames, 20.46 s of audio, make 1,024 x 64 x 256 values.
#[test]
#[ignore = "needs a GPU"]
fn a_convolution_is_right_on_both_sides_of_the_limit() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let up = |v: &[f32]| gpu.upload(v).unwrap();
    let (channels, mel) = (256, 128);
    let (w, b) = (data(channels * 9, 2, 0.5), data(channels, 3, 0.5));
    for frames in [2046, 2047] {
        let g = Conv2dGeometry {
            in_h: frames,
            in_w: mel,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        let x = data(mel * frames, 1, 3.0);
        let n = g.out_h() * g.out_w() * channels;
        assert_eq!(n >= OVER, frames == 2047, "the sizes straddle the limit");
        let out = gpu.alloc(n).unwrap();
        gpu.conv2d_single_channel_cl_d(
            &up(&x),
            1,
            frames,
            g,
            channels,
            &up(&w),
            &up(&b),
            true,
            &out,
        )
        .unwrap();
        let mut want = vec![0.0; n];
        conv2d_single_channel_cl(&x, 1, frames, g, channels, &w, &b, true, &mut want).unwrap();
        assert_close(&format!("conv {frames} frames"), &out, &want, 1e-6);
    }
}

/// Tensor-core linears first copy their input to f16, 256 values a workgroup.
#[test]
#[ignore = "needs a GPU"]
fn a_placed_linear_is_right_past_the_limit() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, k, n) = (65_552, 256, 16);
    let (x, w) = (data(rows * k, 4, 1.0), data(n * k, 5, 1.0));
    let placed = gpu
        .place_linear(&LinearWeight::F32(w.clone()), n, k)
        .unwrap();
    let out = gpu.alloc(rows * n).unwrap();
    gpu.linear_placed_d(&gpu.upload(&x).unwrap(), rows, &placed, None, &out)
        .unwrap();
    let mut want = vec![0.0; rows * n];
    CpuKernelBackend::scalar()
        .linear_out_by_in(&x, rows, k, &w, n, None, &mut want)
        .unwrap();
    // Rounding both sides to f16 costs up to 2^-10 of the sum of the products'
    // sizes; over 256 products of either sign that is within 1e-3 of the largest.
    assert_close(placed.kind(), &out, &want, 1e-3);
}

#[test]
#[ignore = "needs a GPU"]
fn elementwise_operations_are_right_past_the_limit() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let up = |v: &[f32]| gpu.upload(v).unwrap();
    let (x, y) = (data(OVER, 6, 2.0), data(OVER, 7, 2.0));
    let yd = up(&y);
    let zip =
        |f: fn(f32, f32) -> f32| -> Vec<f32> { x.iter().zip(&y).map(|(x, y)| f(*x, *y)).collect() };

    let d = up(&x);
    gpu.add_inplace_d(&d, &yd).unwrap();
    assert_close("add", &d, &zip(|x, y| x + y), 1e-6);

    let d = up(&x);
    gpu.mul_inplace_d(&d, &yd).unwrap();
    assert_close("mul", &d, &zip(|x, y| x * y), 1e-6);

    let d = up(&x);
    gpu.add_scaled_inplace_d(&d, &yd, 0.5).unwrap();
    assert_close("add_scaled", &d, &zip(|x, y| x + 0.5 * y), 1e-6);

    let d = up(&x);
    gpu.relu_inplace_d(&d).unwrap();
    assert_close("relu", &d, &zip(|x, _| x.max(0.0)), 0.0);

    let d = up(&x);
    gpu.silu_inplace_d(&d).unwrap();
    assert_close("silu", &d, &zip(|x, _| x / (1.0 + (-x).exp())), 1e-6);

    let d = gpu.alloc(OVER + 3).unwrap();
    gpu.copy_into_d(&up(&[1.0, 2.0, 3.0]), &d, 0).unwrap();
    gpu.copy_into_d(&up(&x), &d, 3).unwrap();
    assert_close("copy", &d, &[&[1.0, 2.0, 3.0], &x[..]].concat(), 0.0);

    let (rows, half) = (OVER / 2048, 1024);
    // `glu` halves its input, so it takes twice the values to pass the limit.
    let wide = [&x[..], &y[..]].concat();
    let out = gpu.alloc(2 * rows * half).unwrap();
    gpu.glu_d(&up(&wide), 2 * rows, half, &out).unwrap();
    let mut want = vec![0.0; 2 * rows * half];
    activation::glu_halves(&wide, 2 * rows, half, &mut want).unwrap();
    assert_close("glu", &out, &want, 1e-6);

    let (time, channels, kernel) = (OVER / 1024, 1024, 3);
    let w = data(channels * kernel, 8, 0.5);
    let (scale, shift) = (data(channels, 9, 2.0), data(channels, 10, 1.0));
    let out = gpu.alloc(OVER).unwrap();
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
    let mut want = vec![0.0; OVER];
    conformer::depthwise_affine_silu(&x, time, channels, &w, kernel, &scale, &shift, &mut want)
        .unwrap();
    assert_close("depthwise_affine_silu", &out, &want, 1e-5);
}

/// A kernel that takes its row from the workgroup's place on the grid cannot be
/// wrapped onto a second axis. Where the device has no room it must say so.
#[test]
#[ignore = "needs a GPU"]
fn a_layer_norm_of_too_many_rows_is_an_error_or_right() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let up = |v: &[f32]| gpu.upload(v).unwrap();
    let (rows, hidden) = (65_536, 4);
    let x = data(rows * hidden, 11, 3.0);
    let (w, b) = (data(hidden, 12, 1.0), data(hidden, 13, 0.5));
    let out = gpu.alloc(rows * hidden).unwrap();
    let done = gpu.layer_norm_d(&up(&x), rows, hidden, &up(&w), &up(&b), 1e-5, &out);
    // The first axis takes far more on CUDA and ROCm.
    if cfg!(any(feature = "cubecl-cuda", feature = "cubecl-hip")) {
        done.unwrap();
        let mut want = vec![0.0; rows * hidden];
        ocelotl_kernels::layer_norm_scalar(&x, rows, hidden, &w, &b, 1e-5, &mut want);
        assert_close("layer_norm", &out, &want, 1e-5);
    } else {
        let error = done
            .expect_err("65,536 rows do not fit one axis")
            .to_string();
        assert!(
            error.contains("layer_norm_d") && error.contains("65536"),
            "{error}"
        );
    }
}
