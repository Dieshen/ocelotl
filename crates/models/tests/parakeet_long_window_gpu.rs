//! Parakeet's subsampler on the GPU for windows over 20 s, against the CPU one.
//!
//! It works on whole mel frames, so it is where a long window first needs more
//! workgroups than one axis of a dispatch takes. On Vulkan the transcript came
//! back empty with no error. Random weights: no model file needed.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-models --features cubecl-vulkan
//! --test parakeet_long_window_gpu -- --ignored --nocapture`

#![cfg(feature = "_gpu")]

use std::sync::Arc;

use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode, CubeClKernelBackend, LinearWeight};
use ocelotl_models::parakeet::audio::{PARAKEET_MEL_BINS, ParakeetFeatures};
use ocelotl_models::parakeet::device_subsample::DeviceSubsampler;
use ocelotl_models::parakeet::subsample::{
    SUBSAMPLE_CHANNELS, SUBSAMPLE_KERNEL, SubsampleWeights, subsample, subsampled_frames,
};

fn values(len: usize, seed: u32, amp: f32) -> Vec<f32> {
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

/// Amplitudes keep every stage's output near 1, so a mistake in any moves the
/// result.
fn weights(d_model: usize) -> SubsampleWeights {
    let c = SUBSAMPLE_CHANNELS;
    let k = SUBSAMPLE_KERNEL * SUBSAMPLE_KERNEL;
    let flat = c * subsampled_frames(PARAKEET_MEL_BINS);
    SubsampleWeights {
        conv0_w: values(c * k, 1, 0.5),
        conv0_b: values(c, 2, 0.2),
        dw1_w: values(c * k, 3, 0.5),
        dw1_b: values(c, 4, 0.2),
        pw1_w: values(c * c, 5, 1.0 / 16.0),
        pw1_b: values(c, 6, 0.2),
        dw2_w: values(c * k, 7, 0.5),
        dw2_b: values(c, 8, 0.2),
        pw2_w: values(c * c, 9, 1.0 / 16.0),
        pw2_b: values(c, 10, 0.2),
        linear_w: LinearWeight::F32(values(d_model * flat, 11, 1.0 / 16.0)),
        linear_b: values(d_model, 12, 0.2),
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_long_window_is_subsampled_as_on_the_cpu() {
    let d_model = 1024;
    let w = weights(d_model);
    let cpu = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, 8).expect("avx2");
    // With tensor cores, and without: there each input is copied to f16 first,
    // which is a dispatch of its own. Bounds as in `parakeet_device_encoder_gpu`.
    for (name, backend, bound) in [
        ("cmma", CubeClKernelBackend::new_gpu(0), 1e-3_f32),
        ("f32", CubeClKernelBackend::new_gpu(0).without_cmma(), 1e-5),
    ] {
        let gpu = DeviceSubsampler::place(&w, PARAKEET_MEL_BINS, d_model, Arc::new(backend))
            .expect("place");
        // The last window the first convolution did in one row of workgroups, the
        // first it did not, and one long enough (42 s) for the pointwise linear's
        // copy to f16 to pass the limit as well.
        for frames in [2046, 2047, 4201] {
            let features = ParakeetFeatures {
                frames,
                mel_bins: PARAKEET_MEL_BINS,
                values: values(frames * PARAKEET_MEL_BINS, 13, 2.0),
            };
            let want = subsample(&features, &w, d_model, &cpu).expect("cpu");
            let (got, got_frames) = gpu.run(&features).expect("gpu");
            assert_eq!(got_frames, want.frames);
            let got = got.to_host_owned().expect("readback");
            assert!(got.iter().all(|v| v.is_finite()), "{name} {frames} frames");
            let scale = want.values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(&want.values)
                .fold(0.0_f32, |m, (g, c)| m.max((g - c).abs()));
            eprintln!("LONG_WINDOW {name} {frames} frames: max_abs={worst:.3e} scale={scale:.3e}");
            assert!(scale > 0.5, "reference too small to test anything");
            assert!(
                worst <= bound * scale,
                "{name}, {frames} frames: {worst} off (scale {scale})"
            );
        }
    }
}
