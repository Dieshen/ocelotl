//! The GPU Gemma4 model with a key/value cache, against whole passes without
//! one. Needs a GPU and a model file, so ignored by default:
//!
//! `OCELOTL_GEMMA4_GGUF_PATH=... cargo test --release -p ocelotl-models
//! --features cubecl-vulkan --test gemma4_device_cache -- --ignored --nocapture
//! --test-threads 1`

#![cfg(feature = "_gpu")]

use std::time::Instant;

use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, KernelBackend};
use ocelotl_loader::inspect_gguf;
use ocelotl_models::gemma::gemma4::device::Gemma4DeviceModel;
use ocelotl_models::gemma::{Gemma4Config, load_gemma4_text_model_from_gguf};

/// llama.cpp's limit for a backend's matrix product against its CPU.
const NMSE: f64 = 5e-4;
/// A top token may differ only where the whole pass prefers its own by less
/// than this. Chosen, not measured.
const TIE_NATS: f32 = 0.01;

fn model() -> Gemma4DeviceModel {
    let path = std::env::var("OCELOTL_GEMMA4_GGUF_PATH").expect("GGUF path");
    let mut config = Gemma4Config::try_from(&inspect_gguf(path.as_ref()).unwrap()).unwrap();
    config.multimodal = false;
    let cpu = std::sync::Arc::new(CpuKernelBackend::scalar());
    let model = load_gemma4_text_model_from_gguf(&path, config, cpu).unwrap();
    Gemma4DeviceModel::place(model, CubeClKernelBackend::new_gpu(0)).unwrap()
}

/// Ordinary vocabulary without repeats, after the start token.
fn text(len: usize) -> Vec<TokenId> {
    (0..len as u32)
        .map(|i| TokenId(if i == 0 { 2 } else { 1000 + 97 * i % 250_000 }))
        .collect()
}

fn top(logits: &[f32]) -> usize {
    (0..logits.len())
        .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
        .unwrap()
}

/// The NMSE of `got`, after checking it and the top token.
fn check(what: &str, got: &[f32], want: &[f32]) -> f64 {
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| f64::from(g - w).powi(2))
        .sum();
    let nmse = error / want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>();
    assert!(nmse <= NMSE, "{what}: NMSE {nmse:e}");
    let (g, w) = (top(got), top(want));
    if g != w {
        let lead = want[w] - want[g];
        println!("{what}: top token {g}, not {w}, which leads by {lead:.4} nats");
        assert!(lead < TIE_NATS, "{what}: another top token");
    }
    nmse
}

#[test]
#[ignore = "needs a GPU and a pinned Gemma4 GGUF"]
fn cached_steps_give_the_logits_of_whole_passes() {
    let model = model();
    let vocab = model.config().tokenizer_token_count;

    // One new token at a time, across the 512-row window and a block of 64.
    let (prompt, steps) = (1024, 256);
    let tokens = text(prompt + steps);
    let whole = model.prefill_logits_from(&tokens, prompt - 1).unwrap();
    let mut cache = model.new_cache(tokens.len()).unwrap();
    let logits = model.extend(&mut cache, &tokens[..prompt]).unwrap();
    assert!(
        logits == model.prefill(&tokens[..prompt]).unwrap(),
        "a prompt into an empty cache is not the pass without one"
    );
    let mut worst = 0.0_f64;
    let (backend, mut settled) = (CubeClKernelBackend::new_gpu(0), 0);
    for i in 0..steps {
        if i == 8 {
            settled = backend.live_allocations();
        }
        let logits = model
            .extend(&mut cache, &tokens[prompt + i..][..1])
            .unwrap();
        let want = &whole[(i + 1) * vocab..][..vocab];
        worst = worst.max(check(&format!("step {i}"), &logits, want));
    }
    // Each token added eight or so before, and each one made the next slower.
    let more = backend.live_allocations().saturating_sub(settled);
    println!("{settled} allocations after 8 tokens, {more} more at the end");
    assert!(more < 8, "writing {} tokens left {more} behind", steps - 8);
    assert_eq!(cache.len(), tokens.len());
    println!("{steps} single tokens after {prompt}: worst NMSE {worst:.2e}");
    let full = model.extend(&mut cache, &tokens[..1]);
    assert!(full.is_err(), "a full cache took another token");

    // The same text however it is cut.
    let tokens = text(700);
    let want = model.prefill(&tokens).unwrap();
    for cuts in [&[1, 699][..], &[350, 350], &[513, 100, 87], &[63, 1, 636]] {
        let mut cache = model.new_cache(900).unwrap();
        let mut at = 0;
        let mut logits = Vec::new();
        for n in cuts {
            logits = model.extend(&mut cache, &tokens[at..at + n]).unwrap();
            at += n;
        }
        let nmse = check(&format!("cut {cuts:?}"), &logits, &want);
        println!("cut {cuts:?}: NMSE {nmse:.2e}");
        // Going back and reading the end again gives the same bits.
        cache.truncate(at - cuts[cuts.len() - 1]);
        let again = model
            .extend(&mut cache, &tokens[at - cuts[cuts.len() - 1]..])
            .unwrap();
        assert!(
            again == logits,
            "cut {cuts:?}: a repeat after truncate differs"
        );
    }
}

/// Text written through the cache, for the prompts llama.cpp's CPU completed.
///
/// Gated: every token is the one a whole pass over the same text picks, and
/// prompt 0 goes on with " Paris.". Reported only: where the text first leaves
/// llama.cpp's and by how much. llama.cpp's own CUDA build leaves it too, on
/// four of the eight (docs/validation/parity.md).
#[test]
#[ignore = "needs a GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn written_text_is_what_whole_passes_write() {
    const END_OF_TURN: usize = 106;
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/gemma4/greedy_cpu_q4_k_m.json"
    );
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
    let ids = |value: &serde_json::Value| -> Vec<usize> {
        let ids = value.as_array().unwrap().iter();
        ids.map(|id| id.as_u64().unwrap() as usize).collect()
    };
    let limit = fixture["n_predict"].as_u64().unwrap() as usize;
    let model = model();
    let vocab = model.config().tokenizer_token_count;
    let prompts = fixture["prompts"].as_array().unwrap();
    assert_eq!(prompts.len(), 8);
    let mut worst = 0.0_f64;
    for (number, prompt) in prompts.iter().enumerate() {
        let reference = ids(&prompt["tokens"]);
        let mut text: Vec<TokenId> = ids(&prompt["prompt_tokens"])
            .iter()
            .map(|id| TokenId(*id as u32))
            .collect();
        let start = text.len();
        let mut cache = model.new_cache(start + limit).unwrap();
        let mut steps = vec![model.extend(&mut cache, &text).unwrap()];
        let mut written = vec![top(&steps[0])];
        while written.len() < limit && written[written.len() - 1] != END_OF_TURN {
            text.push(TokenId(written[written.len() - 1] as u32));
            let logits = model.extend(&mut cache, &text[text.len() - 1..]).unwrap();
            written.push(top(&logits));
            steps.push(logits);
        }

        let whole = model.prefill_logits_from(&text, start - 1).unwrap();
        assert_eq!(whole.len(), steps.len() * vocab);
        for (i, (got, want)) in steps.iter().zip(whole.chunks_exact(vocab)).enumerate() {
            worst = worst.max(check(&format!("prompt {number}, token {i}"), got, want));
        }
        if number == 0 {
            assert_eq!(written[..2], [9079, 236_761], "expected \" Paris.\"");
        }

        let cuda = &prompt["cuda_first_divergence"];
        let same = written.iter().zip(&reference).take_while(|(a, b)| a == b);
        let at = same.count();
        if at == written.len() && at == reference.len() {
            println!(
                "prompt {number}: all {at} tokens are llama.cpp CPU's (its CUDA leaves at {cuda})"
            );
        } else {
            let (row, theirs) = (&steps[at], reference[at]);
            let lead = row[written[at]] - row[theirs];
            let rank = 1 + row.iter().filter(|logit| **logit > row[theirs]).count();
            println!(
                "prompt {number}: leaves llama.cpp CPU's text at token {at} (its CUDA at {cuda}); its \
                 token {theirs} is choice {rank} here, {lead:.3} nats behind {}",
                written[at]
            );
        }
    }
    println!("worst NMSE against whole passes: {worst:.2e}");
}

/// Tokens written a second, at least `SECONDS` of steady work for each context.
/// The per-layer gate turns the hidden state to f16 before any norm. A value past
/// what f16 holds must end as an error, wherever it appears, never as an answer.
#[test]
#[ignore = "needs a GPU and a pinned Gemma4 GGUF"]
fn a_hidden_value_past_f16_is_an_error() {
    const ROWS: usize = 600;
    let model = model();
    let b = model.backend();
    let tokens = text(ROWS);
    let layers = model.config().block_count;
    let run = |plant: Option<(usize, usize, f32)>| {
        let (mut hidden, prompt) = model.start(&tokens).unwrap();
        let mut kv = Vec::with_capacity(layers);
        for index in 0..layers {
            if let Some((_, row, value)) = plant.filter(|p| p.0 == index) {
                let mut values = hidden.to_host_owned().unwrap();
                let width = values.len() / ROWS;
                values[row * width + 7] = value;
                hidden = b.upload(&values).unwrap();
            }
            let source = model.kv_source(index).and_then(|s: usize| -> Option<&_> {
                let made: &Option<_> = &kv[s];
                made.as_ref()
            });
            let made = model
                .layer(index, &hidden, &prompt, source, &mut |_, _| Ok(()))
                .unwrap();
            kv.push(made);
        }
        model.logits(&hidden, ROWS, ROWS - 1)
    };
    assert!(run(None).is_ok());
    // Below the limit the pass still answers, so the errors come from the size.
    assert!(run(Some((3, 200, 3.0e4))).is_ok());
    for value in [1.0e6, -1.0e6] {
        for (layer, row) in [(0, 0), (3, 200), (16, 10), (23, 599), (30, 599), (41, 599)] {
            let got = run(Some((layer, row, value)));
            assert!(
                got.is_err(),
                "{value} in layer {layer}, row {row} gave an answer"
            );
        }
    }
}

#[test]
#[ignore = "needs an idle GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn cached_decode_timing() {
    const SECONDS: f64 = 60.0;
    let model = model();
    for context in [128, 1024, 4096] {
        let room = 512;
        let mut cache = model.new_cache(context + room).unwrap();
        let started = Instant::now();
        let mut next = top(&model.extend(&mut cache, &text(context)).unwrap());
        let prompt = started.elapsed().as_secs_f64();
        let mut steps = Vec::new();
        let started = Instant::now();
        while started.elapsed().as_secs_f64() < SECONDS {
            if cache.len() == cache.capacity() {
                cache.truncate(context);
            }
            let step = Instant::now();
            let logits = model.extend(&mut cache, &[TokenId(next as u32)]).unwrap();
            next = top(&logits);
            steps.push(step.elapsed().as_secs_f64() * 1e3);
        }
        let average = steps.len() as f64 / started.elapsed().as_secs_f64();
        steps.sort_by(f64::total_cmp);
        println!(
            "{context} tokens of context: {average:.1} tokens/s, median step {:.1} ms, 99th \
             percentile {:.1}, slowest {:.1}; the prompt took {prompt:.2} s",
            steps[steps.len() / 2],
            steps[steps.len() * 99 / 100],
            steps[steps.len() - 1],
        );
    }
}
