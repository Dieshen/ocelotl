//! The device-resident encoder on the GPU, against the CPU encoder, on the
//! real checkpoint. Needs a GPU and local artifacts, so ignored by default:
//!
//! `OCELOTL_PARAKEET_GGUF=... OCELOTL_PARAKEET_REF_DIR=... cargo test --release
//! -p ocelotl-models --features cubecl-vulkan --test parakeet_device_encoder_gpu
//! -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

mod common;

use std::sync::Arc;

use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode, CubeClKernelBackend};
use ocelotl_models::parakeet::model::ParakeetModel;

fn fixtures() -> (std::path::PathBuf, std::path::PathBuf) {
    match (
        common::env_path("OCELOTL_PARAKEET_GGUF"),
        common::env_path("OCELOTL_PARAKEET_REF_DIR"),
    ) {
        (Some(g), Some(r)) => (g, r),
        _ => panic!("set OCELOTL_PARAKEET_GGUF and OCELOTL_PARAKEET_REF_DIR"),
    }
}

#[test]
#[ignore = "needs a GPU and local artifacts"]
fn gpu_encoder_transcribes_the_reference_clip_like_the_cpu_encoder() {
    let (gguf, ref_dir) = fixtures();
    let cpu = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, 8).expect("avx2");
    let audio = common::read_f32(&ref_dir.join("parity_jfk_audio.f32"));
    let want: Vec<u32> = common::read_i32(&ref_dir.join("decode").join("tokens.i32"))
        .into_iter()
        .map(|v| v as u32)
        .collect();

    let cpu_model = ParakeetModel::from_gguf(&gguf).expect("gguf");
    let gpu_model = cpu_model
        .clone()
        .with_device_encoder(Arc::new(CubeClKernelBackend::new_gpu(0)))
        .expect("place encoder");
    let kind = gpu_model.device_encoder().expect("placed").linear_kind();
    eprintln!("PARAKEET_GPU_ENCODER linear_kind={kind}");

    let (h_cpu, frames) = cpu_model.encode_audio(&audio, &cpu).expect("cpu encode");
    let (h_gpu, frames_gpu) = gpu_model.encode_audio(&audio, &cpu).expect("gpu encode");
    assert_eq!(frames, frames_gpu);
    let scale = h_cpu.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let worst = h_gpu
        .iter()
        .zip(&h_cpu)
        .fold(0.0_f32, |m, (g, c)| m.max((g - c).abs()));
    let mean = h_gpu
        .iter()
        .zip(&h_cpu)
        .map(|(g, c)| (g - c).abs())
        .sum::<f32>()
        / h_cpu.len() as f32;
    eprintln!(
        "PARAKEET_GPU_ENCODER frames={frames} max_abs={worst:.3e} mean_abs={mean:.3e} scale={scale:.3e}"
    );

    // f16 linears differ from f32 by about 2.8e-4 of scale per GEMM (kernels
    // parity); over 24 blocks the measured hidden-state error is 1.6e-3 of
    // scale. 1e-2 leaves about 6x margin while still catching a broken op.
    assert!(
        worst <= 1e-2 * scale,
        "GPU encoder hidden states differ by {worst} (scale {scale})"
    );

    let got = gpu_model
        .decode_audio(&audio, &cpu)
        .expect("gpu decode")
        .tokens;
    assert_eq!(
        got, want,
        "GPU-encoder tokens differ from the reference decode"
    );
}

#[test]
#[ignore = "needs a GPU and local artifacts"]
fn gpu_subsampler_matches_the_cpu_subsampler() {
    use ocelotl_kernels::KernelBackend;
    use ocelotl_models::parakeet::audio::{PARAKEET_MEL_BINS, parakeet_log_mel_on};
    use ocelotl_models::parakeet::device_subsample::DeviceSubsampler;
    use ocelotl_models::parakeet::subsample::subsample;

    let (gguf, ref_dir) = fixtures();
    let cpu = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, 8).expect("avx2");
    let audio = common::read_f32(&ref_dir.join("parity_jfk_audio.f32"));
    let model = ParakeetModel::from_gguf(&gguf).expect("gguf");
    let w = &model.weights().subsample;
    let features = parakeet_log_mel_on(&audio, &cpu).expect("mel");
    let want = subsample(&features, w, 1024, &cpu).expect("cpu subsample");
    let scale = want.values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));

    // f16 must hold every value the tensor-core linears see. The largest is
    // the output itself (the activations feeding it are ReLU outputs of
    // log-mel features normalized per bin); keep a 4x margin under f16's max.
    assert!(
        scale < 65504.0 / 4.0,
        "subsampler output {scale} is too close to f16's range"
    );
    // f32: the same f32 math in another order (direct taps instead of im2col,
    // a column-permuted final linear), so only rounding order differs; 1e-5 is
    // the same bound as the CPU-backend unit test.
    // CMMA: each product rounds both operands to f16, 2^-11 relative each, so
    // at most 2^-10 of |x||w| per term. Without cancellation in the 256- and
    // 4096-term dot products that is 2^-10 ~ 1e-3 of the output scale; the
    // three GEMMs do not compound because ReLU and the next layer's sum average
    // the errors rather than adding them coherently. This is a bound under that
    // no-cancellation assumption, not a fit: measured 1.5e-4.
    for (name, backend, bound) in [
        ("cmma", CubeClKernelBackend::new_gpu(0), 1e-3_f32),
        ("f32", CubeClKernelBackend::new_gpu(0).without_cmma(), 1e-5),
    ] {
        let backend: Arc<dyn KernelBackend> = Arc::new(backend);
        let dev = DeviceSubsampler::place(w, PARAKEET_MEL_BINS, 1024, backend).expect("place");
        let (got, frames) = dev.run(&features).expect("gpu subsample");
        assert_eq!(frames, want.frames);
        let got = got.to_host_owned().expect("readback");
        let worst = got
            .iter()
            .zip(&want.values)
            .fold(0.0_f32, |m, (g, c)| m.max((g - c).abs()));
        eprintln!(
            "PARAKEET_GPU_SUBSAMPLE {name} {dev:?} frames={frames} max_abs={worst:.3e} scale={scale:.3e} rel={:.2e}",
            worst / scale
        );
        assert!(
            worst <= bound * scale,
            "{name}: GPU subsampler differs from the CPU one by {worst} (scale {scale})"
        );
    }
}
