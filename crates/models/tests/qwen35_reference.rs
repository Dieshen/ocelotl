//! The `qwen35` text model against llama.cpp's own tensors, step by step, as
//! `tools/llama-trace` writes them.

use std::path::{Path, PathBuf};

use ocelotl_core::TokenId;
use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode, SharedKernelBackend};
use ocelotl_models::qwen::{ExpertsShape, FeedForward, Qwen35Model};

/// The most a step may differ, as squared error over squared size. Chosen for Gemma4's
/// layers and kept for this model before its first run.
const MAX_NMSE: f64 = 5e-4;

fn kernels() -> SharedKernelBackend {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let backend = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads);
    std::sync::Arc::new(backend.expect("a CPU backend"))
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let four = bytes.chunks_exact(4);
    four.map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// llama.cpp's tensor of that name: the last one, where the graph uses a name twice.
fn reference(dir: &Path, name: &str) -> Option<Vec<f32>> {
    let numbered = (2..10).rev().map(|n| format!("{name}.{n}.f32"));
    let path = numbered
        .chain([format!("{name}.f32")])
        .map(|file| dir.join(file))
        .find(|path| path.exists())?;
    Some(floats(&std::fs::read(path).unwrap()[32..]))
}

fn nmse(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let square = |x: f64| x * x;
    let pairs = || {
        got.iter()
            .zip(want)
            .map(|(g, w)| (f64::from(*g), f64::from(*w)))
    };
    let error: f64 = pairs().map(|(g, w)| square(g - w)).sum();
    error / pairs().map(|(_, w)| square(w)).sum::<f64>()
}

fn tokens(dir: &Path) -> Vec<TokenId> {
    let tokens = std::fs::read(dir.join("tokens.u32")).expect("the trace's tokens");
    let four = tokens.chunks_exact(4);
    four.map(|b| TokenId(u32::from_le_bytes(b.try_into().unwrap())))
        .collect()
}

/// How much smaller the share of an expert may be that this model takes in place of one
/// that llama.cpp takes: 1%. My own number, chosen after the 35B-A3B had two such tokens
/// among 2,560, whose experts were 0.09% and 0.005% apart.
const LEVEL: f32 = 0.01;

/// Tokens that take other experts than llama.cpp's shares say, and how far apart those
/// shares have the largest that is missing and the smallest that was taken. `own` are the
/// experts this model takes.
fn other_choices(own: &[f32], theirs: &[f32], count: usize) -> Vec<(usize, f32)> {
    let used = own.len() * count / theirs.len();
    let tokens = own.chunks_exact(used).zip(theirs.chunks_exact(count));
    let other = tokens.enumerate().filter_map(|(token, (own, shares))| {
        let own: Vec<usize> = own.iter().map(|expert| *expert as usize).collect();
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| shares[b].total_cmp(&shares[a]));
        // The order among those taken changes nothing.
        let missing = order[..used].iter().find(|expert| !own.contains(expert))?;
        let smallest = own.iter().map(|&e| shares[e]).fold(f32::INFINITY, f32::min);
        Some((token, 1.0 - smallest / shares[*missing]))
    });
    other.collect()
}

/// Every step of every layer that the folder has a tensor for: name and difference.
/// Each layer starts from llama.cpp's own input to it. Eight-bit activations turn the
/// last bit of a number into a whole step, so two builds of llama.cpp are 8e-3 apart
/// after 24 layers; carried along, that would hide what a layer does. For the same reason
/// each token takes the experts that llama.cpp took: which ones this model would have
/// taken is held to its shares here, by [`LEVEL`].
fn compare_layers(model: &Qwen35Model, dir: &Path) -> Vec<(String, f64)> {
    let mut found = Vec::new();
    let mut hidden = reference(dir, "model.input_embed").expect("the embedding");
    for layer in 0..model.config().layers {
        let mut own = Vec::new();
        let mut seen = |name: &str, got: &[f32]| {
            if name.starts_with("ffn_moe_topk") {
                own = got.to_vec();
            }
            if let Some(want) = reference(dir, name) {
                found.push((name.to_string(), nmse(got, &want)));
            }
        };
        let shares = reference(dir, &format!("ffn_moe_probs-{layer}"));
        model
            .layer_observed(layer, &mut hidden, shares.as_deref(), &mut seen)
            .expect("the layer must run");
        if let FeedForward::Experts(shape) = model.config().feed_forward {
            let shares = shares.expect("llama.cpp's shares of the experts");
            assert_eq!(own.len() * shape.count, shares.len() * shape.used);
            for (token, gap) in other_choices(&own, &shares, shape.count) {
                println!("layer {layer}, token {token}: other experts, {gap:.2e} apart");
                assert!(gap <= LEVEL, "layer {layer}, token {token}: {gap:e} apart");
            }
        }
        hidden = reference(dir, &format!("l_out-{layer}")).expect("every layer's output");
    }
    found
}

/// The same for a whole pass: the two ends, and what has built up after each layer.
fn compare_pass(model: &Qwen35Model, dir: &Path) -> Vec<(String, f64)> {
    let mut found = Vec::new();
    let mut seen = |name: &str, got: &[f32]| {
        if !name.contains('-') || name.starts_with("l_out") {
            let want = reference(dir, name).unwrap_or_else(|| panic!("no {name}"));
            found.push((name.to_string(), nmse(got, &want)));
        }
    };
    let state = &mut model.new_state();
    model
        .extend_observed(state, &tokens(dir), 0, &mut seen)
        .expect("the prompt must run");
    found
}

/// The same for the tiny model, whose weights are f32: nothing rounds but the keys and
/// values, which llama.cpp keeps in 16 bits. Half a unit there is 2.4e-7 as squared
/// error; the limit leaves room for four of them. Chosen before the first run.
const MAX_TINY_NMSE: f64 = 1e-6;

fn tiny() -> (PathBuf, Qwen35Model) {
    tiny_in("tiny")
}

fn tiny_in(folder: &str) -> (PathBuf, Qwen35Model) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/qwen35");
    let dir = fixtures.join(folder);
    let model = Qwen35Model::load(&dir.join("model.gguf"), kernels()).expect("the tiny model");
    (dir, model)
}

#[test]
fn the_tiny_model_matches_llama_cpp() {
    let (dir, model) = tiny();
    let shape = model.config().delta;
    assert_eq!((shape.key_heads, shape.value_heads), (2, 6));
    assert!(model.config().own_output);
    let mut found = compare_pass(&model, &dir);
    assert_eq!(found.len(), 3 + 5, "{found:?}");
    let layers = compare_layers(&model, &dir);
    assert_eq!(layers.len(), 2 * 5, "{layers:?}");
    found.extend(layers);
    for (name, nmse) in &found {
        assert!(*nmse <= MAX_TINY_NMSE, "{name}: {nmse:e} of {found:?}");
    }
}

/// A `qwen35moe`: six experts of which a token takes two, and a shared one. Held to the
/// same limit as the other, before its first run.
#[test]
fn the_tiny_model_with_experts_matches_llama_cpp() {
    let (dir, model) = tiny_in("tiny_experts");
    let shape = ExpertsShape {
        count: 6,
        used: 2,
        width: 20,
        shared_width: 28,
    };
    assert_eq!(model.config().feed_forward, FeedForward::Experts(shape));
    let mut found = compare_pass(&model, &dir);
    assert_eq!(found.len(), 3 + 5, "{found:?}");
    let layers = compare_layers(&model, &dir);
    assert_eq!(layers.len(), 9 * 5, "{layers:?}");
    found.extend(layers);
    for (name, nmse) in &found {
        assert!(*nmse <= MAX_TINY_NMSE, "{name}: {nmse:e} of {found:?}");
    }
    assert_pieces_change_nothing(&model, &tokens(&dir));
}

#[test]
fn only_level_experts_may_change_places() {
    // Two of four; the second and the third are 0.5% apart.
    let shares = [0.4, 0.2, 0.199, 0.1];
    let gap = |own: [f32; 2]| match other_choices(&own, &shares, 4)[..] {
        [] => None,
        [(0, gap)] => Some(gap),
        ref other => panic!("{other:?}"),
    };
    assert_eq!(gap([0.0, 1.0]), None);
    assert_eq!(gap([1.0, 0.0]), None);
    assert!(gap([0.0, 2.0]).unwrap() <= LEVEL);
    // The second and the third are level, but it is another one that was taken,
    assert!(gap([0.0, 3.0]).unwrap() > LEVEL);
    // or the first that is missing.
    assert!(gap([1.0, 2.0]).unwrap() > LEVEL);
}

/// Every expert has to have been chosen by some token, first and second, for the test
/// above to say anything of it.
#[test]
fn the_tiny_models_tokens_take_every_expert() {
    let (dir, model) = tiny_in("tiny_experts");
    let mut taken = [[0; 6]; 2];
    model
        .extend_observed(&mut model.new_state(), &tokens(&dir), 0, &mut |name, x| {
            if name.starts_with("ffn_moe_probs") {
                for shares in x.chunks_exact(6) {
                    let mut order: Vec<usize> = (0..6).collect();
                    order.sort_by(|&a, &b| shares[b].total_cmp(&shares[a]));
                    taken[0][order[0]] += 1;
                    taken[1][order[1]] += 1;
                }
            }
        })
        .unwrap();
    assert!(taken.iter().flatten().all(|n| *n > 0), "{taken:?}");
}

/// The logits of every token, the text given in pieces of these sizes.
fn in_pieces(model: &Qwen35Model, tokens: &[TokenId], sizes: &[usize]) -> Vec<f32> {
    let mut state = model.new_state();
    let (mut logits, mut rest) = (Vec::new(), tokens);
    for &size in sizes.iter().cycle() {
        let (piece, later) = rest.split_at(size.min(rest.len()));
        logits.extend(
            model
                .extend(&mut state, piece, 0)
                .expect("a piece must run"),
        );
        rest = later;
        if rest.is_empty() {
            break;
        }
    }
    assert_eq!(state.len(), tokens.len());
    logits
}

fn assert_pieces_change_nothing(model: &Qwen35Model, tokens: &[TokenId]) {
    let bits = |x: Vec<f32>| -> Vec<u32> { x.into_iter().map(f32::to_bits).collect() };
    let whole = bits(in_pieces(model, tokens, &[tokens.len()]));
    assert_eq!(whole.len(), tokens.len() * model.config().vocab);
    // One is less than the convolution looks back, and seven is more.
    for sizes in [&[1][..], &[2, 1, 7], &[tokens.len() - 1, 1]] {
        assert!(
            bits(in_pieces(model, tokens, sizes)) == whole,
            "pieces of {sizes:?}"
        );
    }
}

#[test]
fn a_text_in_pieces_gives_the_same_bits() {
    let (dir, model) = tiny();
    let tokens = tokens(&dir);
    assert_pieces_change_nothing(&model, &tokens);

    let state = &mut model.new_state();
    let all = model.extend(state, &tokens, 0).unwrap();
    let state = &mut model.new_state();
    let last = model.extend(state, &tokens, tokens.len() - 2).unwrap();
    assert!(all.ends_with(&last) && last.len() == 2 * model.config().vocab);
}

/// A clone is the way back to an earlier token.
#[test]
fn a_cloned_state_goes_its_own_way() {
    let (dir, model) = tiny();
    let tokens = tokens(&dir);
    let mut state = model.new_state();
    model.extend(&mut state, &tokens[..20], 0).unwrap();
    let mut kept = state.clone();
    model.extend(&mut state, &tokens[5..20], 0).unwrap();
    let after = model.extend(&mut kept, &tokens[20..], 0).unwrap();
    assert_eq!(
        after,
        model.extend(&mut model.new_state(), &tokens, 20).unwrap()
    );
}

#[test]
fn what_the_model_cannot_read_is_refused() {
    let (_, model) = tiny();
    let state = &mut model.new_state();
    let mut refused = |tokens: &[TokenId], first: usize| {
        let error = model.extend(state, tokens, first).unwrap_err().to_string();
        assert!(state.is_empty());
        error
    };
    let vocab = model.config().vocab as u32;
    assert!(refused(&[TokenId(vocab)], 0).contains("not one of 64"));
    assert!(refused(&[], 0).contains("no row 0"));
    assert!(refused(&[TokenId(1)], 1).contains("no row 1"));
    assert!(refused(&[TokenId(1); 257], 0).contains("more than the model's 256"));
    model
        .extend(state, &[TokenId(vocab - 1); 256], 255)
        .unwrap();
    assert!(model.extend(state, &[TokenId(1)], 0).is_err());
}

#[test]
#[ignore = "requires OCELOTL_QWEN35_GGUF_PATH and OCELOTL_QWEN35_TRACE_DIR, from tools/llama-trace"]
fn local_qwen35_steps_match_llama_cpp() {
    let path = |name: &str| PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name}")));
    let model = Qwen35Model::load(&path("OCELOTL_QWEN35_GGUF_PATH"), kernels()).unwrap();
    let dir = path("OCELOTL_QWEN35_TRACE_DIR");
    for (name, nmse) in compare_pass(&model, &dir) {
        println!("whole pass: {name:24} {nmse:.3e}");
    }
    let found = compare_layers(&model, &dir);
    for (name, nmse) in &found {
        let mark = if *nmse > MAX_NMSE { "  OVER" } else { "" };
        println!("layer alone: {name:28} {nmse:.3e}{mark}");
    }
    // A layer of either kind shows 13 steps or more.
    assert!(found.len() >= 13 * model.config().layers, "{}", found.len());
    let over = found
        .iter()
        .filter(|(_, nmse)| nmse.is_nan() || *nmse > MAX_NMSE);
    assert_eq!(over.count(), 0, "steps over {MAX_NMSE}");
}

#[test]
#[ignore = "requires OCELOTL_QWEN35_GGUF_PATH and OCELOTL_QWEN35_TRACE_DIR, from tools/llama-trace"]
fn local_qwen35_text_in_pieces_gives_the_same_bits() {
    let path = |name: &str| PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name}")));
    let model = Qwen35Model::load(&path("OCELOTL_QWEN35_GGUF_PATH"), kernels()).unwrap();
    let tokens = tokens(&path("OCELOTL_QWEN35_TRACE_DIR"));
    assert_pieces_change_nothing(&model, &tokens[..tokens.len().min(40)]);
}
