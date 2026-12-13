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
