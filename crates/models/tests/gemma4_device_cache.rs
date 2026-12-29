//! The GPU Gemma4 model with a key/value cache, against whole passes without
//! one. Needs a GPU and a model file, so ignored by default:
//!
//! `OCELOTL_GEMMA4_GGUF_PATH=... cargo test --release -p ocelotl-models
//! --features cubecl-vulkan --test gemma4_device_cache -- --ignored --nocapture
//! --test-threads 1`
//!
//! Prompts of more than 8 rows may be multiplied in signed bytes where written
//! tokens are not (docs/validation/parity.md). The tests that hold a written
//! token to a whole pass place the model without that, so they judge the cache
//! and nothing else. The rounded model is held to itself, piece by piece, and
//! what the rounding does to a written token is printed.

#![cfg(feature = "_gpu")]

use std::time::Instant;

use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend};
use ocelotl_loader::inspect_gguf;
use ocelotl_models::gemma::gemma4::device::Gemma4DeviceModel;
use ocelotl_models::gemma::{Gemma4Config, load_gemma4_text_model_from_gguf};

/// llama.cpp's limit for a backend's matrix product against its CPU.
const NMSE: f64 = 5e-4;
/// The limit for a rounded prompt cut in pieces. Chosen, not measured, between
/// two numbers from an RX 6600: correct runs sit near 1e-12, and positions one
/// too low gave one cut only 3.07e-4, which passes [`NMSE`].
const PIECES_NMSE: f64 = 1e-6;
/// A top token may differ only where the whole pass prefers its own by less
/// than this. Chosen, not measured.
const TIE_NATS: f32 = 0.01;

/// The model as everyone else gets it if `rounded`, else without signed bytes.
fn model(rounded: bool) -> Gemma4DeviceModel {
    let path = std::env::var("OCELOTL_GEMMA4_GGUF_PATH").expect("GGUF path");
    let mut config = Gemma4Config::try_from(&inspect_gguf(path.as_ref()).unwrap()).unwrap();
    config.multimodal = false;
    let cpu = std::sync::Arc::new(CpuKernelBackend::scalar());
    let model = load_gemma4_text_model_from_gguf(&path, config, cpu).unwrap();
    let gpu = CubeClKernelBackend::new_gpu(0);
    if rounded {
        let model = Gemma4DeviceModel::place(model, gpu).unwrap();
        println!("prompts in signed bytes: {}", model.rounds_prompts());
        return model;
    }
    let model = Gemma4DeviceModel::place_unrounded(model, gpu).unwrap();
    assert!(!model.rounds_prompts());
    model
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

/// The NMSE of `got`, and by how much `want` prefers its own top token to that
/// of `got`: 0 where they agree.
fn compare(got: &[f32], want: &[f32]) -> (f64, f32) {
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| f64::from(g - w).powi(2))
        .sum();
    let nmse = error / want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>();
    (nmse, want[top(want)] - want[top(got)])
}

/// The NMSE of `got`, after checking it and the top token.
fn check(what: &str, got: &[f32], want: &[f32]) -> f64 {
    check_within(NMSE, what, got, want)
}

fn check_within(limit: f64, what: &str, got: &[f32], want: &[f32]) -> f64 {
    let (nmse, lead) = compare(got, want);
    assert!(nmse <= limit, "{what}: NMSE {nmse:e}");
    let (g, w) = (top(got), top(want));
    if g != w {
        println!("{what}: top token {g}, not {w}, which leads by {lead:.4} nats");
        assert!(lead < TIE_NATS, "{what}: another top token");
    }
    nmse
}

/// Differences that are printed, not judged.
#[derive(Default)]
struct Reported {
    nmse: Vec<f64>,
    leads: Vec<f32>,
}

impl Reported {
    fn add(&mut self, got: &[f32], want: &[f32]) {
        let (nmse, lead) = compare(got, want);
        self.nmse.push(nmse);
        if top(got) != top(want) {
            self.leads.push(lead);
        }
    }

    fn print(mut self, what: &str) {
        self.nmse.sort_by(f64::total_cmp);
        let count = self.nmse.len();
        println!(
            "{what}: {count} tokens, NMSE median {:.2e}, worst {:.2e}, {} over {NMSE:.0e}; {} other \
             top tokens, the whole pass preferring its own by at most {:.3} nats",
            self.nmse[count / 2],
            self.nmse[count - 1],
            self.nmse.iter().filter(|nmse| **nmse > NMSE).count(),
            self.leads.len(),
            self.leads.iter().copied().fold(0.0, f32::max),
        );
    }
}

/// The layers after the last keys and values skip rows whose logits nobody asked
/// for. Asking for all of them is the pass that skips nothing.
#[test]
#[ignore = "needs a GPU and a pinned Gemma4 GGUF"]
fn skipped_rows_change_no_logits() {
    // Kept: all but one, half, the fewest that many-row kernels take, the most
    // that few-row kernels take, and one.
    check_skipped_rows(&model(false), &[1, 350, 691, 692, 699]);
}

/// The same with rounding, for as many kept rows as round. The logit gate reads
/// half of each text this way.
#[test]
#[ignore = "needs a GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn skipped_rounded_rows_change_no_logits() {
    let model = model(true);
    if !model.rounds_prompts() {
        println!("this device does not round: nothing tested");
        return;
    }
    check_skipped_rows(&model, &[1, 350, 691]);
}

fn check_skipped_rows(model: &Gemma4DeviceModel, firsts: &[usize]) {
    let vocab = model.config().tokenizer_token_count;
    // Past the 512-row window, where the first kept row starts one of its own.
    let tokens = text(700);
    let whole = model.prefill_logits_from(&tokens, 0).unwrap();
    assert_eq!(whole.len(), tokens.len() * vocab);
    for &first in firsts {
        let logits = model.prefill_logits_from(&tokens, first).unwrap();
        assert_eq!(logits.len(), (tokens.len() - first) * vocab);
        // Up to 8 rows go through f32 kernels where tensor cores take more rows
        // in f16, so those differ as a written token does.
        let limit = if tokens.len() - first > 8 {
            PIECES_NMSE
        } else {
            NMSE
        };
        let mut worst = 0.0_f64;
        let wanted = whole[first * vocab..].chunks_exact(vocab);
        for (i, (got, want)) in logits.chunks_exact(vocab).zip(wanted).enumerate() {
            let what = format!("from {first}, row {}", first + i);
            worst = worst.max(check_within(limit, &what, got, want));
        }
        println!("rows from {first}: worst NMSE {worst:.2e}");
    }
}

#[test]
#[ignore = "needs a GPU and a pinned Gemma4 GGUF"]
fn cached_steps_give_the_logits_of_whole_passes() {
    let model = model(false);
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

/// A prompt cut into pieces that all round is the whole pass that rounds: every
/// row brings its own scales, so nothing depends on where a piece ends.
#[test]
#[ignore = "needs a GPU and a pinned Gemma4 GGUF"]
fn rounded_pieces_give_the_logits_of_whole_passes() {
    // The fewest rows that round.
    const FEWEST: usize = 9;
    let model = model(true);
    let tokens = text(700);
    // The layers after the last keys and values run for one row, which does not
    // round, so the whole pass has to be one that ends at the same row.
    let mut wholes = std::collections::HashMap::new();
    let cuts = [
        &[350, 350][..],
        &[513, 100, 87],
        &[FEWEST, 682, FEWEST],
        &[64, 65, 571],
    ];
    for cuts in cuts {
        assert!(cuts.iter().all(|n| *n >= FEWEST));
        assert_eq!(cuts.iter().sum::<usize>(), tokens.len());
        let mut cache = model.new_cache(900).unwrap();
        let mut worst = 0.0_f64;
        for n in cuts {
            let at = cache.len();
            let logits = model.extend(&mut cache, &tokens[at..at + n]).unwrap();
            let want = wholes
                .entry(at + n)
                .or_insert_with_key(|end| model.prefill(&tokens[..*end]).unwrap());
            let what = format!("cut {cuts:?}, the {n} rows from {at}");
            worst = worst.max(check_within(PIECES_NMSE, &what, &logits, want));
        }
        println!("cut {cuts:?}: worst NMSE {worst:.2e}");
    }
}

/// Reported only: how far a written token, which is not rounded, is from the
/// whole pass, which is. Both read a rounded prompt.
#[test]
#[ignore = "needs a GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn written_tokens_against_rounded_whole_passes() {
    let model = model(true);
    let vocab = model.config().tokenizer_token_count;
    let (prompt, steps) = (1024, 256);
    let tokens = text(prompt + steps);
    let whole = model.prefill_logits_from(&tokens, prompt).unwrap();
    let mut cache = model.new_cache(tokens.len()).unwrap();
    model.extend(&mut cache, &tokens[..prompt]).unwrap();
    let mut reported = Reported::default();
    for (token, want) in tokens[prompt..].iter().zip(whole.chunks_exact(vocab)) {
        reported.add(&model.extend(&mut cache, &[*token]).unwrap(), want);
    }
    reported.print("single tokens after 1024");

    let mut reported = Reported::default();
    // The first row is the prompt's own, rounded on both sides.
    write_texts(&model, |_, token, got, want| {
        if token > 0 {
            reported.add(got, want);
        }
    });
    reported.print("written text");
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
    let mut worst = 0.0_f64;
    write_texts(&model(false), |prompt, token, got, want| {
        worst = worst.max(check(&format!("prompt {prompt}, token {token}"), got, want));
    });
    println!("worst NMSE against whole passes: {worst:.2e}");
}

/// Complete the fixture's prompts and give `see` the prompt, the token, and the
/// logits it was picked from: the cache's, then a whole pass's.
fn write_texts(model: &Gemma4DeviceModel, mut see: impl FnMut(usize, usize, &[f32], &[f32])) {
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
    let vocab = model.config().tokenizer_token_count;
    let prompts = fixture["prompts"].as_array().unwrap();
    assert_eq!(prompts.len(), 8);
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
            see(number, i, got, want);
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
}

/// Replaying a recorded step has to do what launching it does, to the bit.
#[test]
#[ignore = "needs a GPU that records and a pinned Gemma4 GGUF"]
fn replayed_steps_are_launched_steps() {
    let model = model(true);
    let tokens = text(900);
    let mut launched = model.new_cache(900).unwrap();
    let mut replayed = model.new_cache(900).unwrap().record_steps();
    let mut second = model.new_cache(700).unwrap().record_steps();
    let same = |what: &str, launched: &mut _, replayed: &mut _, tokens: &[TokenId]| {
        let want = model.extend(launched, tokens).unwrap();
        let got = model.extend(replayed, tokens).unwrap();
        assert!(got == want, "{what}: other logits than launched");
    };

    // Across the edge of the 512-token window.
    same("prompt", &mut launched, &mut replayed, &tokens[..505]);
    for i in 505..525 {
        let what = format!("token {i}");
        same(&what, &mut launched, &mut replayed, &tokens[i..=i]);
    }
    assert_eq!(replayed.replays_steps(), Ok(true));
    assert_eq!(launched.replays_steps(), Ok(false));

    // A prompt in between takes memory of its own and gives it back.
    same("more rows", &mut launched, &mut replayed, &tokens[525..800]);
    for i in 800..805 {
        same(
            "after more rows",
            &mut launched,
            &mut replayed,
            &tokens[i..=i],
        );
    }

    // Back to an earlier place, with other tokens after it.
    launched.truncate(100);
    replayed.truncate(100);
    for i in 300..305 {
        same(
            "after going back",
            &mut launched,
            &mut replayed,
            &tokens[i..=i],
        );
    }

    // Two recordings of one model, taking turns, at different places.
    let mut plain = model.new_cache(700).unwrap();
    same("second prompt", &mut plain, &mut second, &tokens[..64]);
    for i in 0..8 {
        let (a, b) = (305 + i, 64 + i);
        same("first of two", &mut launched, &mut replayed, &tokens[a..=a]);
        same("second of two", &mut plain, &mut second, &tokens[b..=b]);
    }
    assert_eq!(second.replays_steps(), Ok(true));
    drop(second);

    // From another thread, and here again.
    std::thread::scope(|threads| {
        let other = threads.spawn(|| {
            for i in 313..317 {
                let what = "on another thread";
                same(what, &mut launched, &mut replayed, &tokens[i..=i]);
            }
        });
        other.join().unwrap();
    });
    same("back here", &mut launched, &mut replayed, &tokens[317..318]);
    assert_eq!(replayed.replays_steps(), Ok(true));
}

/// The token the device picks is the one the host picks from all the logits,
/// launched and replayed.
#[test]
#[ignore = "needs a GPU that records and a pinned Gemma4 GGUF"]
fn the_top_token_is_that_of_the_logits() {
    let model = model(true);
    let tokens = text(700);
    let mut all = model.new_cache(700).unwrap();
    let mut launched = model.new_cache(700).unwrap();
    let mut replayed = model.new_cache(700).unwrap().record_steps();
    let mut check = |tokens: &[TokenId]| {
        let logits = model.extend(&mut all, tokens).unwrap();
        // Of equals the two may take different ones.
        let largest = logits[top(&logits)];
        for cache in [&mut launched, &mut replayed] {
            let (token, logit) = model.extend_top(cache, tokens).unwrap();
            assert_eq!((logits[token.0 as usize], logit), (largest, largest));
        }
    };
    check(&tokens[..500]);
    for token in tokens[500..600].chunks(1) {
        check(token);
    }
    check(&tokens[600..]);
    assert_eq!(replayed.replays_steps(), Ok(true));
}

/// The tokens the device keeps for a sampler are those a sort of all the logits
/// puts first, launched and replayed.
#[test]
#[ignore = "needs a GPU that records and a pinned Gemma4 GGUF"]
fn the_best_tokens_are_those_of_the_logits() {
    const KEEP: usize = 40;
    let model = model(true);
    let tokens = text(700);
    let mut all = model.new_cache(700).unwrap();
    let mut launched = model.new_cache(700).unwrap();
    let mut replayed = model.new_cache(700).unwrap().record_steps();
    let mut check = |tokens: &[TokenId]| {
        let logits = model.extend(&mut all, tokens).unwrap();
        let mut want = logits.clone();
        want.sort_by(|a, b| b.total_cmp(a));
        want.truncate(KEEP);
        for cache in [&mut launched, &mut replayed] {
            let best = model.extend_best(cache, tokens, KEEP).unwrap();
            // Of equals the two may take different ones, so the logits are compared.
            let kept: Vec<f32> = best.iter().map(|(_, logit)| *logit).collect();
            assert_eq!(kept, want);
            let mut seen = std::collections::HashSet::new();
            for (token, logit) in best {
                assert_eq!(logits[token.0 as usize], logit, "{token:?}");
                assert!(seen.insert(token.0), "{token:?} twice");
            }
        }
    };
    check(&tokens[..500]);
    for token in tokens[500..600].chunks(1) {
        check(token);
    }
    check(&tokens[600..]);
    assert_eq!(replayed.replays_steps(), Ok(true));
    // A refused request leaves the cache as it was.
    let mut empty = model.new_cache(8).unwrap();
    for keep in [0, 1025] {
        assert!(model.extend_best(&mut empty, &tokens[..2], keep).is_err());
        assert_eq!(empty.len(), 0);
    }
}

/// Tokens written a second, at least `SECONDS` of steady work for each context.
/// `OCELOTL_TIMING_CONTEXT=4096` times that one alone, on a card still cool.
/// `OCELOTL_TIMING_REPLAY=1` replays the steps, `OCELOTL_TIMING_TOP=1` has the
/// device pick the token, `OCELOTL_TIMING_BEST=40` has it keep that many for the
/// host to pick from.
#[test]
#[ignore = "needs an idle GPU and the pinned Q4_K_M Gemma4 GGUF"]
fn cached_decode_timing() {
    const SECONDS: f64 = 60.0;
    let model = model(true);
    let contexts = match std::env::var("OCELOTL_TIMING_CONTEXT") {
        Ok(only) => vec![only.parse().expect("a number of tokens")],
        Err(_) => vec![128, 1024, 4096],
    };
    for context in contexts {
        let room = 512;
        let mut cache = model.new_cache(context + room).unwrap();
        let on_device = std::env::var_os("OCELOTL_TIMING_TOP").is_some();
        let keep: Option<usize> = std::env::var("OCELOTL_TIMING_BEST")
            .ok()
            .map(|keep| keep.parse().expect("a number of tokens"));
        assert!(!on_device || keep.is_none(), "one way at a time");
        let replay = std::env::var_os("OCELOTL_TIMING_REPLAY").is_some();
        if replay {
            cache = cache.record_steps();
        }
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
            let token = [TokenId(next as u32)];
            next = if let Some(keep) = keep {
                model.extend_best(&mut cache, &token, keep).unwrap()[0].0.0 as usize
            } else if on_device {
                model.extend_top(&mut cache, &token).unwrap().0.0 as usize
            } else {
                top(&model.extend(&mut cache, &token).unwrap())
            };
            steps.push(step.elapsed().as_secs_f64() * 1e3);
        }
        let average = steps.len() as f64 / started.elapsed().as_secs_f64();
        assert_eq!(cache.replays_steps(), Ok(replay));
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
