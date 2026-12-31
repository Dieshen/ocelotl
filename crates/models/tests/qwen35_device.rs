//! The GPU Qwen3.5 model against the CPU one, which is held to llama.cpp by
//! `qwen35_reference.rs`.
//!
//! Each layer is fed the CPU's own input, so that an error can neither add up nor hide
//! behind another. On the real file the CPU side multiplies the packed weights in f32:
//! its usual kernels round the inputs to 8 bits as llama.cpp does, and the GPU does not.
//!
//! Needs a GPU, so ignored by default; the tests of the tiny model need no other file:
//! `cargo test --release -p ocelotl-models --features cubecl-vulkan
//! --test qwen35_device -- --ignored --nocapture --test-threads 1`

#![cfg(feature = "_gpu")]

#[path = "common/exact.rs"]
mod exact;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use exact::{ExactLinears, should_round};
use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode, CubeClKernelBackend, SharedKernelBackend};
use ocelotl_models::qwen::{ExpertsShape, FeedForward, Qwen35DeviceModel, Qwen35Model};

/// llama.cpp's limit for a backend against its CPU after a matrix product. For the real
/// file. Like the next one, chosen before the first run.
const MAX_NMSE: f64 = 5e-4;
/// The same steps, held closer: a step that is 0.2% too large. Chosen after the first run,
/// which was at most 4.4e-7 on CUDA, because the limit above did not see a 2% error in the
/// DeltaNet's decay (3.4e-5) or in the scale of attention (4.4e-4).
const MAX_CLOSE_NMSE: f64 = 4e-6;
/// The tiny model's weights are f32, and nothing rounds: the limit its CPU run has
/// against llama.cpp.
const MAX_TINY_NMSE: f64 = 1e-6;

fn nmse(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let square = |x: f64| x * x;
    let pairs = got.iter().zip(want);
    let error: f64 = pairs.map(|(g, w)| square(f64::from(g - w))).sum();
    error / want.iter().map(|w| square(f64::from(*w))).sum::<f64>()
}

fn scalar() -> CpuKernelBackend {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads).expect("a CPU backend")
}

/// The dense one, and the one with experts.
const TINY: [&str; 2] = ["tiny", "tiny_experts"];

fn tiny() -> (Qwen35Model, Qwen35DeviceModel, Vec<TokenId>) {
    tiny_in(TINY[0])
}

fn tiny_in(folder: &str) -> (Qwen35Model, Qwen35DeviceModel, Vec<TokenId>) {
    tiny_with(folder, 0)
}

/// With the experts of the last `host_layers` layers on the host.
fn tiny_with(folder: &str, host_layers: usize) -> (Qwen35Model, Qwen35DeviceModel, Vec<TokenId>) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/qwen35");
    let dir = fixtures.join(folder);
    let load = || Qwen35Model::load(&dir.join("model.gguf"), Arc::new(scalar())).unwrap();
    let tokens = std::fs::read(dir.join("tokens.u32")).unwrap();
    let tokens = tokens.chunks_exact(4);
    let tokens = tokens.map(|b| TokenId(u32::from_le_bytes(b.try_into().unwrap())));
    let backend = CubeClKernelBackend::new_gpu(0);
    let gpu = Qwen35DeviceModel::place_part(load(), backend, host_layers).unwrap();
    (load(), gpu, tokens.collect())
}

/// How much smaller the share of an expert may be that the device takes in place of one
/// that the CPU takes: that of `qwen35_reference.rs`.
const LEVEL: f32 = 0.01;

/// Fails if the device's `logits` make a token take an expert whose share is well below
/// that of one it leaves out, by the CPU's `shares`.
fn check_choice(layer: usize, logits: &[f32], shares: &[f32], shape: ExpertsShape) {
    let order = |x: &[f32]| -> Vec<usize> {
        let mut order: Vec<usize> = (0..x.len()).collect();
        order.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
        order.truncate(shape.used);
        order
    };
    let tokens = logits.chunks_exact(shape.count);
    for (token, (logits, shares)) in tokens.zip(shares.chunks_exact(shape.count)).enumerate() {
        let (taken, due) = (order(logits), order(shares));
        let Some(missing) = due.iter().find(|expert| !taken.contains(expert)) else {
            continue;
        };
        let least = taken
            .iter()
            .map(|&e| shares[e])
            .fold(f32::INFINITY, f32::min);
        let gap = 1.0 - least / shares[*missing];
        println!("layer {layer}, token {token}: other experts, {gap:.2e} apart");
        assert!(gap <= LEVEL, "layer {layer}, token {token}: {gap:e} apart");
    }
}

/// The local model on the device, loaded with `kernels`. With
/// `OCELOTL_QWEN35_HOST_LAYERS` the experts of as many layers stay on the host.
fn local_device_model(kernels: SharedKernelBackend, round: bool) -> Qwen35DeviceModel {
    let model = Qwen35Model::load(&local_path(), kernels).unwrap();
    let backend = CubeClKernelBackend::new_gpu(0);
    let host_layers = std::env::var("OCELOTL_QWEN35_HOST_LAYERS");
    let host_layers = host_layers.map_or(0, |n| n.parse().expect("a number of layers"));
    let placed = if round {
        Qwen35DeviceModel::place_part(model, backend, host_layers)
    } else {
        Qwen35DeviceModel::place_part_unrounded(model, backend, host_layers)
    };
    placed.unwrap()
}

fn local_path() -> PathBuf {
    let path = std::env::var("OCELOTL_QWEN35_GGUF_PATH").expect("OCELOTL_QWEN35_GGUF_PATH");
    PathBuf::from(path)
}

/// `rows` tokens of the texts that the tokenizer is checked with: many languages, code
/// and odd characters.
fn mixed_text(rows: usize) -> Vec<TokenId> {
    let file = "../../fixtures/tokenizer/llama_tokenize_b11606_qwen35_2b_q4_k_m.json";
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(file)).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(&text).unwrap();
    let cases = fixture["cases"].as_array().unwrap().iter();
    let ids = cases.flat_map(|case| case["ids"].as_array().unwrap());
    let tokens: Vec<TokenId> = ids
        .map(|id| TokenId(id.as_u64().unwrap() as u32))
        .take(rows)
        .collect();
    assert_eq!(tokens.len(), rows);
    tokens
}

/// `a` and `b`, rows of these widths, side by side.
fn beside(a: &[f32], b: &[f32], width: usize) -> Vec<f32> {
    let pairs = a.chunks_exact(width).zip(b.chunks_exact(width));
    pairs.flat_map(|(a, b)| [a, b].concat()).collect()
}

/// Every step of every layer: name and difference. The device makes some steps in one
/// go that the CPU shows apart; those are put together here.
fn compare_layers(
    cpu: &Qwen35Model,
    gpu: &Qwen35DeviceModel,
    tokens: &[TokenId],
) -> Vec<(String, f64)> {
    let cfg = cpu.config();
    let mut inputs = Vec::new();
    let mut state = cpu.new_state();
    cpu.extend_observed(&mut state, tokens, tokens.len() - 1, &mut |name, x| {
        if name == "model.input_embed" || name.starts_with("l_out") {
            inputs.push(x.to_vec());
        }
    })
    .unwrap();
    let mut found = Vec::new();
    for (layer, input) in inputs.iter().take(cfg.layers).enumerate() {
        // The device first: the CPU then takes the experts that the device took.
        let mut got = Vec::new();
        gpu.layer_observed(layer, input, &mut |name, x| {
            got.push((name.to_string(), x.to_host_owned()?));
            Ok(())
        })
        .unwrap();
        let logits = got.iter().find(|(name, _)| name == "ffn_moe_logits");
        let logits = logits.map(|(_, logits)| logits.as_slice());

        let mut want = BTreeMap::new();
        cpu.layer_observed(layer, &mut input.clone(), logits, &mut |name, x| {
            let name = name.strip_suffix(&format!("-{layer}")).unwrap();
            let twice = want.insert(name.to_string(), x.to_vec());
            assert!(twice.is_none(), "two steps are called {name}");
        })
        .unwrap();
        if cfg.recurrent[layer] {
            let kept: Vec<f32> = want["gate"].iter().map(|x| x.exp()).collect();
            let rates = beside(&kept, &want["beta_sigmoid"], 1);
            want.insert("rates".to_string(), rates);
            let width = cfg.delta.key_heads * cfg.delta.width;
            let (q, k) = (&want["q_conv_predelta"], &want["k_conv_predelta"]);
            let both = beside(q, k, width);
            want.insert("queries_and_keys".to_string(), both);
        }
        let mut steps = if cfg.recurrent[layer] { 12 } else { 11 };
        if let FeedForward::Experts(shape) = cfg.feed_forward {
            steps += 3;
            check_choice(layer, logits.unwrap(), &want["ffn_moe_probs"], shape);
        }
        assert_eq!(got.len(), steps);
        let steps = got.iter();
        found.extend(steps.map(|(name, got)| {
            let nmse = nmse(got, &want[name.as_str()]);
            (format!("{name}-{layer}"), nmse)
        }));
    }
    found
}

/// Prints the worst layer of each step, and fails if any is over `limit`.
fn judge(found: &[(String, f64)], limit: f64) {
    let mut worst: BTreeMap<&str, (f64, &str)> = BTreeMap::new();
    for (name, nmse) in found {
        let (step, layer) = name.rsplit_once('-').unwrap();
        let entry = worst.entry(step).or_insert((0.0, layer));
        // Written so that NaN is the worst.
        if !matches!(nmse.partial_cmp(&entry.0), Some(order) if order.is_le()) {
            *entry = (*nmse, layer);
        }
    }
    for (step, (nmse, layer)) in worst {
        println!("{step:24} {nmse:.2e} (layer {layer})");
    }
    let over = found
        .iter()
        .filter(|(_, nmse)| nmse.is_nan() || *nmse > limit);
    let over: Vec<_> = over.collect();
    assert!(over.is_empty(), "over {limit:e}: {over:?}");
}

/// The logits of every token, the text given in pieces of these sizes.
fn in_pieces(model: &Qwen35DeviceModel, tokens: &[TokenId], sizes: &[usize]) -> Vec<f32> {
    let mut state = model.new_state(tokens.len()).unwrap();
    let (mut logits, mut rest) = (Vec::new(), tokens);
    for &size in sizes.iter().cycle() {
        let (piece, later) = rest.split_at(size.min(rest.len()));
        logits.extend(model.extend(&mut state, piece, 0).unwrap());
        rest = later;
        if rest.is_empty() {
            break;
        }
    }
    assert_eq!(state.len(), tokens.len());
    logits
}

#[test]
#[ignore = "needs a GPU"]
fn the_tiny_models_layers_match_the_cpu() {
    for folder in TINY {
        let (cpu, gpu, tokens) = tiny_in(folder);
        // Up to 8 rows take kernels of their own.
        for rows in [tokens.len(), 5, 1] {
            println!("{folder}, {rows} rows:");
            judge(&compare_layers(&cpu, &gpu, &tokens[..rows]), MAX_TINY_NMSE);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_tiny_models_logits_match_the_cpu_in_any_pieces() {
    for folder in TINY {
        println!("{folder}:");
        logits_match_the_cpu_in_any_pieces(tiny_in(folder));
    }
}

fn logits_match_the_cpu_in_any_pieces(
    (cpu, gpu, tokens): (Qwen35Model, Qwen35DeviceModel, Vec<TokenId>),
) {
    let want = cpu.extend(&mut cpu.new_state(), &tokens, 0).unwrap();
    for sizes in [
        &[tokens.len()][..],
        &[1],
        &[2, 1, 7, 12],
        &[tokens.len() - 1, 1],
    ] {
        let got = in_pieces(&gpu, &tokens, sizes);
        // Token by token: a wrong one could hide among forty.
        let vocab = gpu.config().vocab;
        let rows = got.chunks_exact(vocab).zip(want.chunks_exact(vocab));
        let worst = rows.map(|(got, want)| nmse(got, want)).fold(0.0, f64::max);
        println!("pieces of {sizes:?}: worst token's NMSE {worst:.2e}");
        assert!(worst <= MAX_TINY_NMSE, "pieces of {sizes:?}: {worst:e}");
    }
    let state = &mut gpu.new_state(tokens.len()).unwrap();
    let last = gpu.extend(state, &tokens, tokens.len() - 2).unwrap();
    assert_eq!(last.len(), 2 * gpu.config().vocab);
    assert!(nmse(&last, &want[want.len() - last.len()..]) <= MAX_TINY_NMSE);
}

#[test]
#[ignore = "needs a GPU"]
fn a_copied_state_goes_its_own_way() {
    let (_, gpu, tokens) = tiny();
    let whole = in_pieces(&gpu, &tokens, &[20]);
    let mut state = gpu.new_state(tokens.len()).unwrap();
    gpu.extend(&mut state, &tokens[..20], 0).unwrap();
    let mut kept = gpu.copy_state(&state).unwrap();
    assert_eq!((kept.len(), kept.capacity()), (20, tokens.len()));
    gpu.extend(&mut state, &tokens[5..20], 0).unwrap();
    // On another thread, whose own queue the steps must not take.
    let after = std::thread::scope(|scope| {
        let read = scope.spawn(|| gpu.extend(&mut kept, &tokens[20..], 0));
        read.join().unwrap().unwrap()
    });
    assert!(
        whole.ends_with(&after),
        "the copy changed with the original"
    );
}

/// A replayed step has to do what launching it does, to the bit: to the logits, and to the
/// state, which it changes in place.
fn assert_replays_as_launched(model: &Qwen35DeviceModel, tokens: &[TokenId]) {
    let new_state = || model.new_state(tokens.len()).unwrap();
    let (mut launched, mut replayed) = (new_state(), new_state().record_steps());
    let same = |what: &str, launched: &mut _, replayed: &mut _, tokens: &[TokenId]| {
        let want = model.extend(launched, tokens, 0).unwrap();
        let got = model.extend(replayed, tokens, 0).unwrap();
        assert!(got == want, "{what}: other logits than launched");
    };
    // From the first token on, whose state is all zeros.
    for (i, token) in tokens[..8].chunks(1).enumerate() {
        same(&format!("token {i}"), &mut launched, &mut replayed, token);
    }
    assert_eq!(replayed.replays_steps(), Ok(true));
    assert_eq!(launched.replays_steps(), Ok(false));
    // A piece in between takes memory of its own and gives it back.
    same("more rows", &mut launched, &mut replayed, &tokens[8..20]);
    same(
        "after more rows",
        &mut launched,
        &mut replayed,
        &tokens[20..21],
    );

    // A copy has a recording of its own; the two take turns, with other tokens.
    let mut other = model.copy_state(&launched).unwrap();
    let mut copy = model.copy_state(&replayed).unwrap();
    for i in 0..6 {
        let (a, b) = (21 + i, 1 + i);
        same("the first", &mut launched, &mut replayed, &tokens[a..=a]);
        same("the copy", &mut other, &mut copy, &tokens[b..=b]);
    }
    assert_eq!(copy.replays_steps(), Ok(true));
    drop(copy);

    // From another thread, and here again.
    std::thread::scope(|threads| {
        let other = threads.spawn(|| {
            for token in tokens[27..31].chunks(1) {
                same("another thread", &mut launched, &mut replayed, token);
            }
        });
        other.join().unwrap();
    });
    // To the last place there is.
    for token in tokens[31..].chunks(1) {
        same("back here", &mut launched, &mut replayed, token);
    }
    assert!(model.extend(&mut replayed, &tokens[..1], 0).is_err());
    assert_eq!(replayed.len(), tokens.len());
    assert_eq!(replayed.replays_steps(), Ok(true));
}

/// What the device picks is what the host picks from all the logits, launched and replayed.
fn assert_picks_as_the_host(model: &Qwen35DeviceModel, tokens: &[TokenId], keep: usize) {
    let new_state = || model.new_state(tokens.len()).unwrap();
    let mut all = new_state();
    let mut top = [new_state(), new_state().record_steps()];
    let mut best = [new_state(), new_state().record_steps()];
    let mut check = |tokens: &[TokenId]| {
        let logits = model.extend(&mut all, tokens, tokens.len() - 1).unwrap();
        let mut want = logits.clone();
        want.sort_by(|a, b| b.total_cmp(a));
        want.truncate(keep);
        // Of equals the two may take different ones, so the logits are compared.
        for state in &mut top {
            let (token, logit) = model.extend_top(state, tokens).unwrap();
            assert_eq!((logits[token.0 as usize], logit), (want[0], want[0]));
        }
        for state in &mut best {
            let best = model.extend_best(state, tokens, keep).unwrap();
            let kept: Vec<f32> = best.iter().map(|(_, logit)| *logit).collect();
            assert_eq!(kept, want);
            let own = best.iter().all(|(t, logit)| logits[t.0 as usize] == *logit);
            assert!(own, "a logit of another token");
        }
    };
    check(&tokens[..12]);
    tokens[12..24].chunks(1).for_each(&mut check);
    check(&tokens[24..]);
    assert_eq!(top[1].replays_steps(), Ok(true));
    assert_eq!(best[1].replays_steps(), Ok(true));
}

#[test]
#[ignore = "needs a GPU that records"]
fn the_tiny_model_replays_as_launched() {
    for folder in TINY {
        let (_, gpu, tokens) = tiny_in(folder);
        assert_replays_as_launched(&gpu, &tokens);
        assert_picks_as_the_host(&gpu, &tokens, 10);
    }
    let (_, gpu, tokens) = tiny();
    // A refused request leaves the state as it was.
    let mut empty = gpu.new_state(8).unwrap();
    for keep in [0, 1025] {
        assert!(gpu.extend_best(&mut empty, &tokens[..2], keep).is_err());
    }
    assert!(gpu.extend_top(&mut empty, &[]).is_err());
    assert!(empty.is_empty());
    gpu.extend_top(&mut empty, &tokens[..2]).unwrap();
}

/// Some layers' experts on the host, and all of them.
#[test]
#[ignore = "needs a GPU"]
fn experts_may_stay_on_the_host() {
    for host_layers in [1, 2, 5] {
        println!("{host_layers} layers on the host:");
        let (cpu, gpu, tokens) = tiny_with("tiny_experts", host_layers);
        assert_eq!(gpu.host_layers(), host_layers);
        for rows in [tokens.len(), 1] {
            judge(&compare_layers(&cpu, &gpu, &tokens[..rows]), MAX_TINY_NMSE);
        }
        // Asked to record, it says why it does not, and goes on.
        let mut plain = gpu.new_state(tokens.len()).unwrap();
        let mut asked = gpu.new_state(tokens.len()).unwrap().record_steps();
        for token in tokens[..6].chunks(1) {
            let want = gpu.extend(&mut plain, token, 0).unwrap();
            assert!(gpu.extend(&mut asked, token, 0).unwrap() == want);
        }
        assert!(asked.replays_steps().unwrap_err().contains("on the host"));
        logits_match_the_cpu_in_any_pieces((cpu, gpu, tokens));
    }
    let backend = CubeClKernelBackend::new_gpu(0);
    for (folder, host_layers) in [("tiny", 1), ("tiny_experts", 6)] {
        let (cpu, _, _) = tiny_in(folder);
        let placed = Qwen35DeviceModel::place_part(cpu, backend.clone(), host_layers);
        assert!(placed.is_err(), "{host_layers} layers of {folder}");
    }
}

/// Another model's recording must not be replayed for this one. The two have different
/// weights: with the same ones, nobody could tell whose were read.
#[test]
#[ignore = "needs a GPU that records"]
fn a_recording_is_of_one_model() {
    let (_, one, tokens) = tiny();
    let two = other_tiny();
    let new_state = || one.new_state(tokens.len()).unwrap();
    let first = &tokens[..1];
    let logits = one.extend(&mut new_state(), first, 0).unwrap();
    let others = two.extend(&mut new_state(), first, 0).unwrap();
    assert!(nmse(&others, &logits) > 1e-3, "the two models are alike");

    let (mut state, mut plain) = (new_state().record_steps(), new_state());
    for token in tokens[..6].chunks(1) {
        one.extend(&mut state, token, 0).unwrap();
        one.extend(&mut plain, token, 0).unwrap();
    }
    assert_eq!(state.replays_steps(), Ok(true));
    let mut go_on = |model: &Qwen35DeviceModel, tokens: &[TokenId]| {
        for token in tokens.chunks(1) {
            let want = model.extend(&mut plain, token, 0).unwrap();
            assert!(model.extend(&mut state, token, 0).unwrap() == want);
        }
    };
    go_on(&two, &tokens[6..10]);
    // Its own model may go on with it, and it may outlive that model.
    go_on(&one, &tokens[10..14]);
    drop(one);
    go_on(&two, &tokens[14..18]);
}

/// The tiny model with other values in the last tensor of the file.
fn other_tiny() -> Qwen35DeviceModel {
    let file = "../../fixtures/qwen35/tiny/model.gguf";
    let mut bytes = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(file)).unwrap();
    let last = bytes.len() - 256 * size_of::<f32>();
    for value in bytes[last..].chunks_exact_mut(4) {
        let other = f32::from_le_bytes((&*value).try_into().unwrap()) * 1.5;
        value.copy_from_slice(&other.to_le_bytes());
    }
    let name = format!("ocelotl-other-tiny-{}.gguf", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, bytes).unwrap();
    let model = Qwen35Model::load(&path, Arc::new(scalar()));
    std::fs::remove_file(&path).unwrap();
    Qwen35DeviceModel::place(model.unwrap(), CubeClKernelBackend::new_gpu(0)).unwrap()
}

#[test]
#[ignore = "needs a GPU that records and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_replays_as_launched() {
    let model = local_device_model(Arc::new(scalar()), true);
    let tokens = mixed_text(64);
    assert_replays_as_launched(&model, &tokens);
    assert_picks_as_the_host(&model, &tokens, 40);
}

#[test]
#[ignore = "needs a GPU"]
fn what_the_device_model_cannot_read_is_refused() {
    let (_, gpu, tokens) = tiny();
    let context = gpu.config().context_length;
    assert!(gpu.new_state(0).is_err());
    assert!(gpu.new_state(context + 1).is_err());
    let state = &mut gpu.new_state(10).unwrap();
    assert!(gpu.extend(state, &tokens[..11], 0).is_err());
    assert!(gpu.extend(state, &[], 0).is_err());
    assert!(gpu.extend(state, &tokens[..2], 2).is_err());
    let unknown = TokenId(gpu.config().vocab as u32);
    assert!(gpu.extend(state, &[unknown], 0).is_err());
    // None of that touched it.
    assert!(state.is_empty());
    let got = gpu.extend(state, &tokens[..10], 9).unwrap();
    assert!(gpu.extend(state, &tokens[..1], 0).is_err(), "it is full");
    let fresh = &mut gpu.new_state(10).unwrap();
    assert!(gpu.extend(fresh, &tokens[..10], 9).unwrap() == got);
}

#[test]
#[ignore = "needs a GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_layers_match_the_cpu() {
    // The device's first: the host then holds only the experts that stay on it, and not
    // two whole models. They are worked out as the CPU's are.
    let kernels = Arc::new(ExactLinears::new(scalar(), false));
    let gpu = local_device_model(kernels.clone(), false);
    let cpu = Qwen35Model::load(&local_path(), kernels.clone()).unwrap();
    let found = compare_layers(&cpu, &gpu, &mixed_text(576));
    kernels.print_peaks();
    judge(&found, MAX_NMSE);
    judge(&found, MAX_CLOSE_NMSE);
}

/// As prompts run, with the CPU side rounding weights and inputs by the same rule,
/// written separately. Only the wide limit: a value on the edge between two steps may
/// go either way.
#[test]
#[ignore = "needs a GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_rounded_layers_match_the_cpu() {
    if !should_round() {
        println!("nothing is rounded on this device");
        return;
    }
    let gpu = local_device_model(Arc::new(scalar()), true);
    let cpu = Arc::new(ExactLinears::new(scalar(), true));
    let cpu = Qwen35Model::load(&local_path(), cpu).unwrap();
    judge(&compare_layers(&cpu, &gpu, &mixed_text(576)), MAX_NMSE);
}

#[test]
#[ignore = "needs a GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_pieces_give_the_logits_of_the_whole() {
    let model = local_device_model(Arc::new(scalar()), false);
    let tokens = mixed_text(200);
    let whole = in_pieces(&model, &tokens, &[tokens.len()]);
    for sizes in [&[1][..], &[2, 1, 7, 60]] {
        let got = in_pieces(&model, &tokens, sizes);
        let nmse = nmse(&got, &whole);
        println!("pieces of {sizes:?}: NMSE {nmse:.2e}");
        assert!(nmse <= MAX_NMSE, "pieces of {sizes:?}: {nmse:e}");
    }
}

/// Tokens a second, for `llama-bench -p 1024 -n 128`: prompts of 1,024, then written
/// tokens after one of 128. At least 60 s of steady work each: a card's first seconds
/// are its fastest. `OCELOTL_TIMING_REPLAY=1` replays the written tokens' steps, and
/// `OCELOTL_TIMING_TOP=1` has the device pick them. A report, not a gate.
#[test]
#[ignore = "needs an idle GPU and OCELOTL_QWEN35_GGUF_PATH"]
fn local_qwen35_speed() {
    const SECONDS: f64 = 60.0;
    const PROMPT: usize = 1024;
    const CONTEXT: usize = 128;
    const ROOM: usize = 512;
    let model = local_device_model(Arc::new(scalar()), true);
    // Calls `work` until the time is up, and prints how fast it did its `tokens`.
    let report = |what: &str, tokens: usize, work: &mut dyn FnMut()| {
        let (started, mut calls) = (Instant::now(), Vec::new());
        while started.elapsed().as_secs_f64() < SECONDS {
            let call = Instant::now();
            work();
            calls.push(call.elapsed().as_secs_f64() * 1e3);
        }
        let speed = (tokens * calls.len()) as f64 / started.elapsed().as_secs_f64();
        calls.sort_by(f64::total_cmp);
        let at = |part: usize| calls[(calls.len() - 1) * part / 100];
        println!(
            "{what}: {speed:.1} tokens/s; ms a call: median {:.2}, 99th percentile {:.2}, slowest {:.2}",
            at(50),
            at(99),
            at(100)
        );
    };

    let prompt = mixed_text(PROMPT);
    let mut read = || {
        let state = &mut model.new_state(PROMPT).unwrap();
        model.extend(state, &prompt, PROMPT - 1).unwrap();
    };
    let started = Instant::now();
    read();
    println!("the first prompt: {:.2} s", started.elapsed().as_secs_f64());
    report("prompts of 1,024", PROMPT, &mut read);

    let replay = std::env::var_os("OCELOTL_TIMING_REPLAY").is_some();
    let on_device = std::env::var_os("OCELOTL_TIMING_TOP").is_some();
    let mut start = model.new_state(CONTEXT + ROOM).unwrap();
    if replay {
        start = start.record_steps();
    }
    let logits = model.extend(&mut start, &prompt[..CONTEXT], CONTEXT - 1);
    let largest = |logits: Vec<f32>| {
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        TokenId(best.unwrap() as u32)
    };
    let first = largest(logits.unwrap());
    let (mut state, mut next) = (model.copy_state(&start).unwrap(), first);
    report("written tokens after 128", 1, &mut || {
        if state.len() == state.capacity() {
            (state, next) = (model.copy_state(&start).unwrap(), first);
        }
        next = if on_device {
            model.extend_top(&mut state, &[next]).unwrap().0
        } else {
            largest(model.extend(&mut state, &[next], 0).unwrap())
        };
    });
    // The state may just have started over.
    println!("replayed: {replay}, now {:?}", state.replays_steps());
}
