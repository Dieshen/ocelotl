//! Prompt speed of the GPU Gemma4 model, for the comparison with
//! `llama-bench -p 1024` in docs/benchmarks/gemma4-gpu.md. A report, not a gate.
//!
//! `OCELOTL_GEMMA4_GGUF_PATH=... cargo test --release -p ocelotl-models
//! --features cubecl-vulkan --test gemma4_device_timing -- --ignored --nocapture`

#![cfg(feature = "_gpu")]

use std::time::Instant;

use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, KernelBackend};
use ocelotl_loader::inspect_gguf;
use ocelotl_models::gemma::gemma4::device::Gemma4DeviceModel;
use ocelotl_models::gemma::{Gemma4Config, load_gemma4_text_model_from_gguf};

const TOKENS: usize = 1024;
const STEADY_SECONDS: f64 = 60.0;

fn model() -> Gemma4DeviceModel {
    let path = std::env::var("OCELOTL_GEMMA4_GGUF_PATH").expect("GGUF path");
    let mut config = Gemma4Config::try_from(&inspect_gguf(path.as_ref()).unwrap()).unwrap();
    config.multimodal = false;
    let cpu = std::sync::Arc::new(CpuKernelBackend::scalar());
    let model = load_gemma4_text_model_from_gguf(&path, config, cpu).unwrap();
    Gemma4DeviceModel::place(model, CubeClKernelBackend::new_gpu(0)).unwrap()
}

/// Where a written token goes: a text of one token takes the same path as one
/// written after a prompt, with the shortest possible attention. If "queue
/// layers" takes most of it, the GPU is waiting to be told what to do.
#[test]
#[ignore = "needs an idle GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn written_token_stages() {
    let model = model();
    let token = [TokenId(2)];
    for _ in 0..200 {
        model.prefill(&token).unwrap();
    }
    stage_times(&model, &token, 500);
}

#[test]
#[ignore = "needs an idle GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn gemma4_device_prefill_timing() {
    let model = model();
    // Ordinary vocabulary, no repeats, as llama-bench's random tokens.
    let tokens: Vec<TokenId> = (0..TOKENS)
        .map(|i| TokenId(if i == 0 { 2 } else { 1000 + 97 * i as u32 }))
        .collect();
    // The first pass compiles the shaders. Each pass ends with the last
    // position's logits on the host, so it includes all the GPU work.
    let started = Instant::now();
    let want = model.prefill(&tokens).unwrap();
    println!("first pass: {:.3} s", started.elapsed().as_secs_f64());
    stage_times(&model, &tokens, 9);
    // Long enough to include slow spells: a deep Vulkan queue runs fast for about
    // ten seconds and then many times slower on an RTX 4080 SUPER.
    let started = Instant::now();
    let mut passes = Vec::new();
    while started.elapsed().as_secs_f64() < STEADY_SECONDS {
        let pass = Instant::now();
        let logits = model.prefill(&tokens).unwrap();
        passes.push(pass.elapsed().as_secs_f64() * 1e3);
        // This fails now and then on Vulkan, for a reason not found yet: see
        // docs/known-issues.md. Keep it exact.
        assert!(logits == want, "a repeated pass gave other logits");
    }
    let average = (TOKENS * passes.len()) as f64 / started.elapsed().as_secs_f64();
    let mut sorted = passes.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let slow: Vec<f64> = passes
        .iter()
        .copied()
        .filter(|ms| *ms > 1.5 * median)
        .collect();
    println!(
        "{TOKENS}-token prompt, {} passes in {STEADY_SECONDS} s: {average:.0} t/s on average, \
         median pass {median:.0} ms, slowest {:.0} ms, {} passes over 1.5x the median taking {:.1} s",
        passes.len(),
        sorted[sorted.len() - 1],
        slow.len(),
        slow.iter().sum::<f64>() / 1e3,
    );
}

/// Where a pass goes: median milliseconds of each stage, waiting for the GPU
/// after each one, so the stages can add up to slightly more than a real pass.
fn stage_times(model: &Gemma4DeviceModel, tokens: &[TokenId], passes: usize) {
    let fence = model.backend().upload(&[1.0; 16]).unwrap();
    let wait = || {
        model.backend().scale_inplace_d(&fence, 1.0).unwrap();
        fence.to_host_owned().unwrap();
    };
    let layers = model.config().block_count;
    let mut stages: [Vec<f64>; 4] = Default::default();
    for _ in 0..passes {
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
        println!("{name:14} {:8.2} ms", times[times.len() / 2]);
    }
}
