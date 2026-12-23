//! Prompt speed of the GPU Gemma4 model, for the comparison with
//! `llama-bench -p 1024` in docs/benchmarks/gemma4-gpu.md. A report, not a gate.
//!
//! `OCELOTL_GEMMA4_GGUF_PATH=... cargo test --release -p ocelotl-models
//! --features cubecl-vulkan --test gemma4_device_timing -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

use std::time::Instant;

use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, KernelBackend};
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
    stage_times(&model, &tokens);
    let rates: Vec<f64> = (0..RUNS)
        .map(|_| {
            let started = Instant::now();
            let logits = model.prefill(&tokens).unwrap();
            let seconds = started.elapsed().as_secs_f64();
            assert!(logits == want, "a repeated pass gave other logits");
            TOKENS as f64 / seconds
        })
        .collect();
    println!(
        "each run, ms: {:.0?}",
        rates
            .iter()
            .map(|r| TOKENS as f64 / r * 1e3)
            .collect::<Vec<_>>()
    );
    let mean = rates.iter().sum::<f64>() / RUNS as f64;
    let sd = (rates.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (RUNS - 1) as f64).sqrt();
    let (min, max) = rates
        .iter()
        .fold((f64::MAX, 0.0_f64), |(lo, hi), r| (lo.min(*r), hi.max(*r)));
    println!(
        "{TOKENS}-token prompt, {RUNS} runs: {mean:.1} t/s (sd {sd:.1}, min {min:.1}, max {max:.1})"
    );
}

/// Where a pass goes: median milliseconds of each stage, waiting for the GPU
/// after each one, so the stages can add up to slightly more than a real pass.
fn stage_times(model: &Gemma4DeviceModel, tokens: &[TokenId]) {
    let fence = model.backend().upload(&[1.0; 16]).unwrap();
    let wait = || {
        model.backend().scale_inplace_d(&fence, 1.0).unwrap();
        fence.to_host_owned().unwrap();
    };
    let layers = model.config().block_count;
    let mut stages: [Vec<f64>; 4] = Default::default();
    for _ in 0..9 {
        let mut lap = Instant::now();
        let mut stage = 0;
        let mut mark = || {
            stages[stage].push(lap.elapsed().as_secs_f64() * 1e3);
            stage += 1;
            lap = Instant::now();
        };
        let (hidden, prompt) = model.start(tokens).unwrap();
        wait();
        mark();
        let mut kv = Vec::with_capacity(layers);
        for index in 0..layers {
            let source = model.kv_source(index).map(|i: usize| &kv[i]);
            let source = source.and_then(|kv: &Option<_>| kv.as_ref());
            let produced = model
                .layer(index, &hidden, &prompt, source, &mut |_, _| Ok(()))
                .unwrap();
            kv.push(produced);
        }
        mark();
        wait();
        mark();
        model
            .logits(&hidden, tokens.len(), tokens.len() - 1)
            .unwrap();
        mark();
    }
    let names = ["embeddings", "queue layers", "finish layers", "logits"];
    for (name, times) in names.iter().zip(&mut stages) {
        times.sort_by(f64::total_cmp);
        println!("{name:14} {:7.1} ms", times[times.len() / 2]);
    }
}
