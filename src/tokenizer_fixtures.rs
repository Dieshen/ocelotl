//! Opt-in checks of ocelotl's GGUF tokenizers against fixtures written by the
//! pinned llama.cpp `llama-tokenize` (`fixtures/tokenizer/llama_tokenize_b11606_*`).
//!
//! Each fixture records the flags it was made with. Ocelotl encodes with the
//! same ones: BOS as the model asks (llama.cpp forces it on for gemma4) and
//! special tokens matched in the text (`parse_special`). A fixture made one
//! way and checked another would pass for the wrong reason.

use std::fs;
use std::path::PathBuf;

use ocelotl_core::{Result, TokenId};
use ocelotl_tokenizer::GgufBpeTokenizer;

use crate::{gguf_tokenizer_spec_from_metadata, load_gguf_tokenizer};
use ocelotl_loader::inspect_gguf_tokenizer;

struct Case {
    category: String,
    text: String,
    ids: Vec<u32>,
}

fn load_fixture(name: &str) -> (serde_json::Value, Vec<Case>) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("tokenizer")
        .join(name);
    let fixture: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("fixture must read"))
            .expect("fixture must parse");
    let flags = &fixture["request_flags"];
    assert_eq!(
        flags["parse_special"], true,
        "fixture made with parse_special"
    );
    assert_eq!(flags["escape"], false, "fixture made without escapes");
    let cases = fixture["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| Case {
            category: c["category"].as_str().unwrap().to_string(),
            text: c["text"].as_str().unwrap().to_string(),
            ids: c["ids"]
                .as_array()
                .expect("ids must be a list")
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect(),
        })
        .collect();
    (fixture, cases)
}

/// Encode every case the way llama-tokenize did, and return the mismatches.
fn mismatches(tokenizer: &GgufBpeTokenizer, cases: &[Case]) -> Vec<String> {
    cases
        .iter()
        .filter_map(|c| {
            let got: Result<Vec<TokenId>> = tokenizer.encode_with_configured_bos(&c.text);
            let got: Vec<u32> = match got {
                Ok(ids) => ids.iter().map(|t| t.0).collect(),
                Err(err) => return Some(format!("[{}] {:?}: error {err}", c.category, c.text)),
            };
            (got != c.ids).then(|| {
                format!(
                    "[{}] {:?}: ocelotl {got:?}, llama.cpp {:?}",
                    c.category, c.text, c.ids
                )
            })
        })
        .collect()
}

fn env_path(var: &str, what: &str) -> PathBuf {
    std::env::var(var)
        .map(PathBuf::from)
        .unwrap_or_else(|_| panic!("set {var} to {what}"))
}

fn assert_matches(fixture: &str, var: &str, what: &str) {
    let (_, cases) = load_fixture(fixture);
    let tokenizer = load_gguf_tokenizer(env_path(var, what)).expect("tokenizer must build");
    let bad = mismatches(&tokenizer, &cases);
    assert!(
        bad.is_empty(),
        "{} of {} cases differ from llama.cpp:\n{}",
        bad.len(),
        cases.len(),
        bad.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
#[ignore = "requires the pinned Gemma4 GGUF; see docs/artifact-preparation.md"]
fn local_gemma4_gguf_tokenizer_matches_llama_tokenize() {
    assert_matches(
        "llama_tokenize_b11606_gemma4_unsloth_q4_k_m.json",
        "OCELOTL_GEMMA4_GGUF_PATH",
        "the pinned gemma-4-E4B-it-Q4_K_M.gguf",
    );
}

#[test]
#[ignore = "requires llama.cpp's models/ggml-vocab-qwen2.gguf at the pinned commit"]
fn local_qwen2_gguf_tokenizer_matches_llama_tokenize() {
    assert_matches(
        "llama_tokenize_b11606_qwen2_ggml_vocab.json",
        "OCELOTL_QWEN2_VOCAB_GGUF_PATH",
        "llama.cpp b11606 models/ggml-vocab-qwen2.gguf",
    );
}

const QWEN35: [&str; 3] = [
    "llama_tokenize_b11606_qwen35_2b_q4_k_m.json",
    "OCELOTL_QWEN35_GGUF_PATH",
    "unsloth's Qwen3.5-2B-Q4_K_M.gguf",
];

#[test]
#[ignore = "requires OCELOTL_QWEN35_GGUF_PATH, unsloth's Qwen3.5-2B-Q4_K_M.gguf"]
fn local_qwen35_gguf_tokenizer_matches_llama_tokenize() {
    let [fixture, var, what] = QWEN35;
    assert_matches(fixture, var, what);
}

/// Qwen2's split is so near Qwen3.5's that only texts with combining marks tell.
#[test]
#[ignore = "requires OCELOTL_QWEN35_GGUF_PATH, unsloth's Qwen3.5-2B-Q4_K_M.gguf"]
fn local_qwen35_vocabulary_through_the_qwen2_scheme_fails() {
    let [fixture, var, what] = QWEN35;
    assert_wrong_scheme_fails(fixture, var, what, "marks", "gpt2", "qwen2");
}

/// The dispatch itself: a vocabulary pushed through the other family's scheme
/// must get the strings where the schemes differ wrong (or refuse to build).
fn assert_wrong_scheme_fails(
    fixture: &str,
    var: &str,
    what: &str,
    category: &str,
    model: &str,
    pre: &str,
) {
    let (_, cases) = load_fixture(fixture);
    let differing: Vec<Case> = cases
        .into_iter()
        .filter(|c| c.category == category)
        .collect();
    assert!(differing.len() >= 10, "fixture keeps its {category} cases");
    let metadata = inspect_gguf_tokenizer(&env_path(var, what)).expect("metadata");
    let mut spec = gguf_tokenizer_spec_from_metadata(&metadata).expect("spec");
    spec.model = Some(model.to_string());
    spec.pre = Some(pre.to_string());
    match GgufBpeTokenizer::from_spec(spec) {
        Err(err) => eprintln!("{model}/{pre} on this vocabulary refuses to build: {err}"),
        Ok(tokenizer) => {
            let bad = mismatches(&tokenizer, &differing);
            eprintln!(
                "{model}/{pre} on this vocabulary: {} of {} {category} cases wrong",
                bad.len(),
                differing.len()
            );
            assert!(
                !bad.is_empty(),
                "the wrong scheme reproduced llama.cpp on every {category} case: \
                 the fixture cannot tell the schemes apart"
            );
        }
    }
}

#[test]
#[ignore = "requires llama.cpp's models/ggml-vocab-qwen2.gguf at the pinned commit"]
fn local_qwen2_vocabulary_through_the_sentencepiece_scheme_fails() {
    assert_wrong_scheme_fails(
        "llama_tokenize_b11606_qwen2_ggml_vocab.json",
        "OCELOTL_QWEN2_VOCAB_GGUF_PATH",
        "llama.cpp b11606 models/ggml-vocab-qwen2.gguf",
        "scheme-differs",
        "gemma4",
        "gemma4",
    );
}

#[test]
#[ignore = "requires the pinned Gemma4 GGUF; see docs/artifact-preparation.md"]
fn local_gemma4_vocabulary_through_the_qwen2_scheme_fails() {
    assert_wrong_scheme_fails(
        "llama_tokenize_b11606_gemma4_unsloth_q4_k_m.json",
        "OCELOTL_GEMMA4_GGUF_PATH",
        "the pinned gemma-4-E4B-it-Q4_K_M.gguf",
        "scheme-differs",
        "gpt2",
        "qwen2",
    );
}
