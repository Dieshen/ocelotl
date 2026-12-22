//! Prompt speed of the GPU Gemma4 model, for the comparison with
//! `llama-bench -p 1024` in docs/benchmarks/gemma4-gpu.md. A report, not a gate.
//!
//! `OCELOTL_GEMMA4_GGUF_PATH=... cargo test --release -p ocelotl-models
//! --features cubecl-vulkan --test gemma4_device_timing -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

use std::time::Instant;

use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend};
use ocelotl_loader::inspect_gguf;
use ocelotl_models::gemma::gemma4::device::Gemma4DeviceModel;
use ocelotl_models::gemma::{Gemma4Config, load_gemma4_text_model_from_gguf};

const TOKENS: usize = 1024;
const RUNS: usize = 20;

#[test]
#[ignore = "needs an idle GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn gemma4_device_prefill_timing() {
    let path = std::env::var("OCELOTL_GEMMA4_GGUF_PATH").expect("GGUF path");
    let mut config = Gemma4Config::try_from(&inspect_gguf(path.as_ref()).unwrap()).unwrap();
    config.multimodal = false;
    let cpu = std::sync::Arc::new(CpuKernelBackend::scalar());
    let model = load_gemma4_text_model_from_gguf(&path, config, cpu).unwrap();
    let model = Gemma4DeviceModel::place(model, CubeClKernelBackend::new_gpu(0)).unwrap();
    // Ordinary vocabulary, no repeats, as llama-bench's random tokens.
    let tokens: Vec<TokenId> = (0..TOKENS)
        .map(|i| TokenId(if i == 0 { 2 } else { 1000 + 97 * i as u32 }))
        .collect();
    // The first pass compiles the shaders. Each pass ends with the last
    // position's logits on the host, so it includes all the GPU work.
    let started = Instant::now();
    let want = model.prefill(&tokens).unwrap();
    println!("first pass: {:.3} s", started.elapsed().as_secs_f64());
    let rates: Vec<f64> = (0..RUNS)
        .map(|_| {
            let started = Instant::now();
            let logits = model.prefill(&tokens).unwrap();
            let seconds = started.elapsed().as_secs_f64();
            assert!(logits == want, "a repeated pass gave other logits");
            TOKENS as f64 / seconds
        })
        .collect();
    let mean = rates.iter().sum::<f64>() / RUNS as f64;
    let sd = (rates.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (RUNS - 1) as f64).sqrt();
    let (min, max) = rates
        .iter()
        .fold((f64::MAX, 0.0_f64), |(lo, hi), r| (lo.min(*r), hi.max(*r)));
    println!(
        "{TOKENS}-token prompt, {RUNS} runs: {mean:.1} t/s (sd {sd:.1}, min {min:.1}, max {max:.1})"
    );
}
