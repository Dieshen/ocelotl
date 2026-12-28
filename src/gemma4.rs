use std::path::Path;

use ocelotl_core::{OcelotlError, Result, TokenizerError};
use ocelotl_loader::{GgufTokenizerMetadata, inspect_gguf_tokenizer};
use ocelotl_tokenizer::{GgufBpeTokenizer, GgufBpeTokenizerSpec};

use crate::gguf_tokenizer::gguf_tokenizer_spec_from_metadata;

pub fn gemma4_gguf_tokenizer_spec_from_metadata(
    metadata: &GgufTokenizerMetadata,
) -> Result<GgufBpeTokenizerSpec> {
    if metadata.model.as_deref() != Some("gemma4") {
        return Err(tokenizer_error(format!(
            "Gemma4 GGUF tokenizer requires tokenizer.ggml.model = \"gemma4\", got {:?}",
            metadata.model
        )));
    }
    gguf_tokenizer_spec_from_metadata(metadata)
}

pub fn load_gemma4_gguf_tokenizer(path: impl AsRef<Path>) -> Result<GgufBpeTokenizer> {
    let metadata = inspect_gguf_tokenizer(path.as_ref())?;
    let spec = gemma4_gguf_tokenizer_spec_from_metadata(&metadata)?;
    GgufBpeTokenizer::from_spec(spec)
}

fn tokenizer_error(message: impl Into<String>) -> OcelotlError {
    OcelotlError::Tokenizer(TokenizerError {
        message: message.into(),
        source: None,
    })
}

#[cfg(test)]
mod confident;
#[cfg(test)]
mod kld;

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeMap, BTreeSet},
        fs,
        path::{Path, PathBuf},
        process::Command,
        time::{SystemTime, UNIX_EPOCH},
    };

    use ocelotl_core::TokenId;
    use ocelotl_loader::inspect_gguf;
    use ocelotl_models::gemma::{
        Gemma4Config, Gemma4NativeProjectionKind, Gemma4Quantization, Gemma4TextModel,
        Gemma4TextWeights, load_gemma4_dequantized_tensors_from_gguf,
        load_gemma4_native_attention_projections_from_gguf,
        load_gemma4_native_attn_q_projections_from_gguf, load_gemma4_text_model_from_gguf,
    };
    use ocelotl_runtime::gemma::prefill;
    use ocelotl_tokenizer::{GgufTokenType, Tokenizer};
    use serde::Deserialize;

    use super::*;

    const GEMMA4_GGUF_REVISION: &str = "c04cb322fd63e347db759a08b6249b867488ccf8";
    const GEMMA4_LOGITS_FIXTURE_NAME: &str = "gemma4_q4_k_m_basic_prompt_logits_reference";

    #[derive(Debug, Deserialize)]
    struct Gemma4TokenizerFixture {
        fixture_version: u32,
        name: String,
        source: String,
        input: String,
        expected_token_ids: Vec<u32>,
        expected_with_bos_token_ids: Vec<u32>,
        decoded: String,
        reference_status: String,
        llama_cpp_reference: LlamaCppTokenizerReference,
    }

    #[derive(Debug, Deserialize)]
    struct LlamaCppTokenizerReference {
        tool: String,
        revision: String,
        source: String,
        bos_free_command: Vec<String>,
        configured_bos_command: Vec<String>,
        expected_stdout_token_ids: Vec<u32>,
        expected_stdout_with_bos_token_ids: Vec<u32>,
    }

    #[derive(Debug, Deserialize)]
    struct Gemma4LogitsReferenceFixture {
        fixture_version: u32,
        name: String,
        source: String,
        input: String,
        token_ids: Vec<u32>,
        selected_logit_token_ids: Vec<u32>,
        tolerance: f32,
        reference_status: String,
        llama_cpp_reference: LlamaCppLogitsReference,
        ocelotl_reference: OcelotlLogitsReference,
        regeneration: String,
    }

    #[derive(Debug, Deserialize)]
    struct LlamaCppLogitsReference {
        tool: String,
        revision: String,
        source: String,
        command: Vec<String>,
    }

    #[derive(Debug, Deserialize)]
    struct OcelotlLogitsReference {
        command: String,
        notes: String,
    }

    #[derive(Debug, Clone, PartialEq)]
    struct LlamaDebugTensorSummary {
        shape: Vec<usize>,
        sum: f32,
        edge_samples: Vec<Vec<f32>>,
    }

    fn tiny_metadata() -> GgufTokenizerMetadata {
        GgufTokenizerMetadata {
            model: Some("gemma4".to_string()),
            pre: None,
            tokens: [
                "<pad>",
                "</s>",
                "<s>",
                "<unk>",
                "<mask>",
                "H",
                "e",
                "l",
                "o",
                "He",
                "Hel",
                "Hell",
                "Hello",
                "<control>",
                "<tool_call>",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            scores: vec![],
            token_types: vec![3, 3, 3, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 3, 4],
            merges: ["H e", "He l", "Hel l", "Hell o"]
                .into_iter()
                .map(String::from)
                .collect(),
            chat_template: Some("{{ bos_token }}{{ messages[0].content }}".to_string()),
            bos_token_id: Some(2),
            eos_token_id: Some(1),
            unknown_token_id: Some(3),
            padding_token_id: Some(0),
            mask_token_id: Some(4),
            add_bos_token: Some(true),
            add_space_prefix: Some(false),
        }
    }

    fn gemma4_tokenizer_fixture_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("tokenizer")
            .join("gemma4_gguf_basic_prompt.json")
    }

    fn gemma4_logits_fixture_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("logits")
            .join(format!("{GEMMA4_LOGITS_FIXTURE_NAME}.json"))
    }

    fn load_gemma4_tokenizer_fixture() -> Gemma4TokenizerFixture {
        let path = gemma4_tokenizer_fixture_path();
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read fixture at {}: {err}", path.display()));
        serde_json::from_str(&raw)
            .unwrap_or_else(|err| panic!("failed to parse fixture at {}: {err}", path.display()))
    }

    fn load_gemma4_logits_fixture() -> Gemma4LogitsReferenceFixture {
        let path = gemma4_logits_fixture_path();
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read fixture at {}: {err}", path.display()));
        serde_json::from_str(&raw)
            .unwrap_or_else(|err| panic!("failed to parse fixture at {}: {err}", path.display()))
    }

    #[test]
    fn gemma4_gguf_tokenizer_fixture_is_well_formed_and_populated() {
        let fixture = load_gemma4_tokenizer_fixture();

        assert_eq!(fixture.fixture_version, 1);
        assert_eq!(fixture.name, "gemma4_gguf_basic_prompt");
        assert!(
            fixture.source.contains(GEMMA4_GGUF_REVISION),
            "fixture source must reference pinned Gemma4 GGUF revision {GEMMA4_GGUF_REVISION}"
        );
        assert!(!fixture.input.is_empty(), "fixture input must be non-empty");
        assert!(
            !fixture.expected_token_ids.is_empty(),
            "Gemma4 GGUF expected_token_ids must be populated"
        );
        assert_eq!(
            fixture.expected_with_bos_token_ids.first().copied(),
            Some(2),
            "Gemma4 GGUF configured-BOS fixture must start with BOS id 2"
        );
        assert!(
            !fixture.decoded.is_empty(),
            "Gemma4 GGUF fixture must pin decoded text"
        );
        assert!(
            fixture.reference_status.contains("llama.cpp"),
            "fixture must describe the llama.cpp reference state"
        );
        assert_eq!(fixture.llama_cpp_reference.tool, "llama-tokenize");
        assert!(
            fixture.llama_cpp_reference.source.contains("llama.cpp"),
            "fixture must name the llama.cpp tokenizer source"
        );
        assert!(
            !fixture.llama_cpp_reference.revision.is_empty(),
            "fixture must declare the intended llama.cpp reference revision"
        );
        assert!(
            fixture
                .llama_cpp_reference
                .bos_free_command
                .iter()
                .any(|arg| arg == "--no-bos"),
            "BOS-free llama.cpp reference command must pass --no-bos"
        );
        assert!(
            !fixture
                .llama_cpp_reference
                .configured_bos_command
                .iter()
                .any(|arg| arg == "--no-bos"),
            "configured-BOS llama.cpp reference command must allow model BOS"
        );
        assert_eq!(
            fixture.llama_cpp_reference.expected_stdout_token_ids, fixture.expected_token_ids,
            "fixture llama.cpp BOS-free stdout must match pinned expected IDs"
        );
        assert_eq!(
            fixture
                .llama_cpp_reference
                .expected_stdout_with_bos_token_ids,
            fixture.expected_with_bos_token_ids,
            "fixture llama.cpp configured-BOS stdout must match pinned expected IDs"
        );
    }

    #[test]
    fn gemma4_q4_k_m_logits_reference_fixture_is_well_formed_and_populated() {
        let fixture = load_gemma4_logits_fixture();

        assert_eq!(fixture.fixture_version, 1);
        assert_eq!(fixture.name, GEMMA4_LOGITS_FIXTURE_NAME);
        assert!(
            fixture.source.contains(GEMMA4_GGUF_REVISION),
            "Gemma4 logits fixture must reference pinned GGUF revision {GEMMA4_GGUF_REVISION}"
        );
        assert_eq!(
            fixture.input, "Hello",
            "logits fixture must stay aligned with the tokenizer fixture prompt"
        );
        assert_eq!(
            fixture.token_ids,
            vec![2, 9259],
            "logits fixture must pin configured-BOS token IDs for the prompt"
        );
        assert!(
            !fixture.selected_logit_token_ids.is_empty(),
            "selected_logit_token_ids must not be empty"
        );
        let unique: BTreeSet<u32> = fixture.selected_logit_token_ids.iter().copied().collect();
        assert_eq!(
            unique.len(),
            fixture.selected_logit_token_ids.len(),
            "selected_logit_token_ids must be unique"
        );
        assert!(
            fixture
                .selected_logit_token_ids
                .iter()
                .all(|token| *token < 262_144),
            "selected Gemma4 logit IDs must fit the pinned artifact vocab"
        );
        assert!(
            fixture.tolerance.is_finite() && fixture.tolerance > 0.0 && fixture.tolerance <= 0.05,
            "Gemma4 logits tolerance must be finite, positive, and explicit"
        );
        assert!(
            fixture.reference_status.contains("llama.cpp"),
            "fixture must describe the llama.cpp reference state"
        );
        assert_eq!(fixture.llama_cpp_reference.tool, "llama-debug");
        assert!(
            fixture.llama_cpp_reference.revision.contains("856c3ad"),
            "fixture must record the pinned llama.cpp reference revision"
        );
        assert!(
            fixture
                .llama_cpp_reference
                .source
                .contains("examples/debug"),
            "fixture must name llama.cpp examples/debug as the logits source"
        );
        assert!(
            fixture
                .llama_cpp_reference
                .command
                .iter()
                .any(|arg| arg == "--save-logits"),
            "llama.cpp logits reference command must save logits"
        );
        assert!(
            fixture
                .llama_cpp_reference
                .command
                .iter()
                .any(|arg| arg == "--logits-output-dir"),
            "llama.cpp logits reference command must choose an output directory"
        );
        let command = &fixture.llama_cpp_reference.command;
        for expected_pair in [
            ["--flash-attn", "off"],
            ["--cache-type-k", "f32"],
            ["--cache-type-v", "f32"],
        ] {
            assert!(
                command
                    .windows(2)
                    .any(|args| args[0] == expected_pair[0] && args[1] == expected_pair[1]),
                "llama.cpp logits reference command must pin {} {}",
                expected_pair[0],
                expected_pair[1]
            );
        }
        assert!(
            command.iter().any(|arg| arg == "--no-repack"),
            "llama.cpp logits reference command must disable repacking"
        );
        assert!(
            fixture
                .ocelotl_reference
                .command
                .contains("cargo test -p ocelotl"),
            "fixture must name the Ocelotl ignored parity command"
        );
        assert!(
            fixture.ocelotl_reference.notes.contains("multimodal"),
            "fixture notes must document the text-only multimodal projection"
        );
        assert!(
            fixture.regeneration.contains("docs/validation/parity.md"),
            "fixture regeneration notes must name the parity docs"
        );
    }

    #[test]
    fn llama_tokenize_ids_parser_accepts_python_style_id_list() {
        assert_eq!(
            parse_llama_tokenize_ids(b" [2, 9259]\r\n").expect("ID list should parse"),
            vec![2, 9259]
        );
    }

    #[test]
    fn llama_tokenize_ids_parser_rejects_non_list_output() {
        let err = parse_llama_tokenize_ids(b"Total number of tokens: 2")
            .expect_err("non-list llama-tokenize output must reject");

        assert!(err.contains("missing '['"), "unexpected parse error: {err}");
    }

    #[test]
    fn llama_debug_logits_parser_extracts_selected_token_values() {
        let parsed =
            parse_llama_debug_selected_logits_text("0: -1.25\n1: 0.5\n9259: 3.75\n", &[9259, 0])
                .expect("selected llama-debug logits should parse");

        assert_eq!(parsed.get(&0), Some(&-1.25));
        assert_eq!(parsed.get(&9259), Some(&3.75));
    }

    #[test]
    fn llama_debug_logits_parser_rejects_missing_selected_token() {
        let err = parse_llama_debug_selected_logits_text("0: -1.25\n", &[0, 2])
            .expect_err("missing selected token must reject");

        assert!(
            err.contains("missing selected logit token id 2"),
            "unexpected parse error: {err}"
        );
    }

    #[test]
    fn llama_debug_logits_parser_rejects_non_contiguous_full_vector() {
        let err = parse_llama_debug_logits_text("0: -1.25\n2: 0.5\n")
            .expect_err("non-contiguous full llama-debug logits must reject");

        assert!(
            err.contains("expected token id 1"),
            "unexpected parse error: {err}"
        );
    }

    #[test]
    fn llama_debug_tensor_summary_parser_extracts_shape_and_sum() {
        let raw = "\
common_debug_cb_eval:              result_norm = (f32)    RMS_NORM(inp{4, 1, 1, 1}, }) = {4, 1, 1, 1}
    [
        [
            [      0.2500,       0.5000,       0.7500,       1.0000  ],
        ],
    ]
    sum = 2.500000
common_debug_cb_eval:            result_output = (f32)    MUL_MAT(out{4, 8, 1, 1}, result_norm{4, 1, 1, 1}) = {8, 1, 1, 1}
    [
        [
            [      1.0000,       2.0000,       3.0000,    ...,       8.0000  ],
        ],
    ]
    sum = 36.000000
";

        let parsed = parse_llama_debug_tensor_summaries(raw, &["result_norm", "result_output"])
            .expect("llama-debug tensor summaries must parse");

        assert_eq!(
            parsed.get("result_norm"),
            Some(&LlamaDebugTensorSummary {
                shape: vec![4, 1, 1, 1],
                sum: 2.5,
                edge_samples: vec![vec![0.25, 0.5, 0.75, 1.0]],
            })
        );
        assert_eq!(
            parsed.get("result_output"),
            Some(&LlamaDebugTensorSummary {
                shape: vec![8, 1, 1, 1],
                sum: 36.0,
                edge_samples: vec![vec![1.0, 2.0, 3.0, 8.0]],
            })
        );
    }

    #[test]
    fn llama_debug_tensor_summary_parser_rejects_missing_tensor() {
        let raw =
            "common_debug_cb_eval: result_norm = (f32) OP(a{1}, }) = {1, 1, 1, 1}\n    sum = 1.0\n";

        let err = parse_llama_debug_tensor_summaries(raw, &["result_norm", "result_output"])
            .expect_err("missing tensor summary must reject");

        assert!(
            err.contains("missing llama-debug tensor summary for result_output"),
            "unexpected parse error: {err}"
        );
    }

    #[test]
    fn llama_debug_tensor_summary_parser_keeps_last_duplicate_tensor() {
        let raw = "\
common_debug_cb_eval: result_norm = (f32) OP(a{1}, }) = {1, 1, 1, 1}
    sum = 1.0
common_debug_cb_eval: result_norm = (f32) OP(a{1}, }) = {1, 1, 1, 1}
    sum = 2.0
";

        let parsed = parse_llama_debug_tensor_summaries(raw, &["result_norm"])
            .expect("duplicate llama-debug tensor summaries should keep the last value");

        assert_eq!(
            parsed.get("result_norm"),
            Some(&LlamaDebugTensorSummary {
                shape: vec![1, 1, 1, 1],
                sum: 2.0,
                edge_samples: Vec::new(),
            })
        );
    }

    #[test]
    fn llama_debug_edge_samples_compare_first_and_last_values_per_token() {
        let values = (0..16).map(|value| value as f32).collect::<Vec<_>>();
        let samples = vec![
            vec![0.0, 1.0, 2.0, 5.0, 6.0, 7.0],
            vec![8.0, 9.0, 10.0, 13.0, 14.0, 15.0],
        ];

        assert_llama_debug_edge_samples_close(
            "selected output",
            &[8, 2, 1, 1],
            &samples,
            &values,
            1e-6,
        );
    }

    #[test]
    fn gemma4_gguf_tokenizer_spec_maps_loader_metadata_without_crate_cycle() {
        let spec = gemma4_gguf_tokenizer_spec_from_metadata(&tiny_metadata())
            .expect("tiny Gemma4 tokenizer metadata should map");

        assert_eq!(spec.model.as_deref(), Some("gemma4"));
        assert_eq!(spec.special_tokens.bos_token_id, Some(TokenId(2)));
        assert_eq!(spec.special_tokens.unknown_token_id, Some(TokenId(3)));
        assert_eq!(spec.token_types[3], GgufTokenType::Unknown);
        assert_eq!(spec.token_types[13], GgufTokenType::Control);
        assert_eq!(spec.token_types[14], GgufTokenType::UserDefined);
        assert!(spec.add_bos_token);
        assert!(!spec.add_space_prefix);
    }

    #[test]
    fn gemma4_gguf_tokenizer_builds_from_loader_metadata() {
        let spec = gemma4_gguf_tokenizer_spec_from_metadata(&tiny_metadata())
            .expect("tiny Gemma4 tokenizer metadata should map");
        let tokenizer =
            GgufBpeTokenizer::from_spec(spec).expect("mapped Gemma4 tokenizer should build");

        assert_eq!(tokenizer.encode("Hello").unwrap(), vec![TokenId(12)]);
        assert_eq!(
            tokenizer.encode_with_configured_bos("Hello").unwrap(),
            vec![TokenId(2), TokenId(12)]
        );
        assert_eq!(
            tokenizer
                .decode(&[TokenId(13), TokenId(12), TokenId(13)])
                .unwrap(),
            "Hello"
        );
        assert_eq!(tokenizer.encode("<tool_call>").unwrap(), vec![TokenId(14)]);
    }

    #[test]
    fn gemma4_gguf_tokenizer_spec_rejects_non_gemma4_metadata() {
        let mut metadata = tiny_metadata();
        metadata.model = Some("llama".to_string());

        let err = gemma4_gguf_tokenizer_spec_from_metadata(&metadata)
            .expect_err("wrong tokenizer model must reject");

        match err {
            OcelotlError::Tokenizer(tokenizer) => assert!(
                tokenizer.message.contains("model = \"gemma4\""),
                "unexpected tokenizer error: {tokenizer}"
            ),
            other => panic!("expected tokenizer error, got {other:?}"),
        }
    }

    #[test]
    fn gemma4_gguf_tokenizer_spec_rejects_unknown_token_type_values() {
        let mut metadata = tiny_metadata();
        metadata.token_types[5] = 99;

        let err = gemma4_gguf_tokenizer_spec_from_metadata(&metadata)
            .expect_err("unknown token_type must reject");

        match err {
            OcelotlError::Tokenizer(tokenizer) => assert!(
                tokenizer.message.contains("token_type value 99"),
                "unexpected tokenizer error: {tokenizer}"
            ),
            other => panic!("expected tokenizer error, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "requires local-artifacts/gemma4_e4b_it_q4_k_m/google_gemma-4-E4B-it-Q4_K_M.gguf or OCELOTL_GEMMA4_GGUF_PATH"]
    fn local_gemma4_q4_k_m_gguf_tokenizer_builds_from_embedded_metadata() {
        let path = local_gemma4_gguf_path();
        assert!(
            path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            path.display()
        );

        let fixture = load_gemma4_tokenizer_fixture();
        let tokenizer =
            load_gemma4_gguf_tokenizer(&path).expect("local Gemma4 GGUF tokenizer must build");
        assert_eq!(tokenizer.special_tokens().bos_token_id, Some(TokenId(2)));
        // unsloth's upload (fixtures/gemma4/llama_cpp_reference.json) sets EOS to
        // `<end_of_turn>` (106); the superseded bartowski upload used `<eos>` (1).
        assert_eq!(tokenizer.special_tokens().eos_token_id, Some(TokenId(106)));
        assert!(tokenizer.add_bos_token());
        assert!(!tokenizer.add_space_prefix());

        let plain = tokenizer
            .encode(&fixture.input)
            .expect("local Gemma4 GGUF tokenizer should encode a basic prompt");
        let plain_raw: Vec<u32> = plain.iter().map(|token| token.0).collect();
        assert_eq!(
            plain_raw, fixture.expected_token_ids,
            "local Gemma4 GGUF tokenizer IDs drifted from fixture"
        );
        let with_bos = tokenizer
            .encode_with_configured_bos(&fixture.input)
            .expect("configured BOS encode should succeed");
        let with_bos_raw: Vec<u32> = with_bos.iter().map(|token| token.0).collect();
        assert_eq!(
            with_bos_raw, fixture.expected_with_bos_token_ids,
            "local Gemma4 GGUF configured-BOS IDs drifted from fixture"
        );
        let decoded = tokenizer
            .decode(&plain)
            .expect("local Gemma4 GGUF tokenizer should decode fixture IDs");
        assert_eq!(decoded, fixture.decoded);
    }

    #[test]
    #[ignore = "requires Gemma4 GGUF plus OCELOTL_LLAMA_TOKENIZE_PATH or local-artifacts/llama_cpp/llama-tokenize.exe; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_gguf_tokenizer_matches_llama_cpp_tokenize_reference() {
        let model_path = local_gemma4_gguf_path();
        assert!(
            model_path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            model_path.display()
        );
        let llama_tokenize = local_llama_tokenize_path();
        assert!(
            llama_tokenize.exists(),
            "missing llama-tokenize at {}; set OCELOTL_LLAMA_TOKENIZE_PATH or see docs/artifact-preparation.md",
            llama_tokenize.display()
        );

        let fixture = load_gemma4_tokenizer_fixture();
        let tokenizer = load_gemma4_gguf_tokenizer(&model_path)
            .expect("local Gemma4 GGUF tokenizer must build");

        let ocelotl_plain: Vec<u32> = tokenizer
            .encode(&fixture.input)
            .expect("Ocelotl Gemma4 GGUF tokenizer should encode fixture input")
            .iter()
            .map(|token| token.0)
            .collect();
        let llama_plain =
            run_llama_tokenize_ids(&llama_tokenize, &model_path, &fixture.input, false);
        assert_eq!(
            llama_plain, fixture.expected_token_ids,
            "fixture must match llama.cpp BOS-free tokenizer output"
        );
        assert_eq!(
            ocelotl_plain, llama_plain,
            "Ocelotl Gemma4 BOS-free tokenizer output must match llama.cpp"
        );

        let ocelotl_with_bos: Vec<u32> = tokenizer
            .encode_with_configured_bos(&fixture.input)
            .expect("Ocelotl Gemma4 GGUF tokenizer should encode fixture input with configured BOS")
            .iter()
            .map(|token| token.0)
            .collect();
        let llama_with_bos =
            run_llama_tokenize_ids(&llama_tokenize, &model_path, &fixture.input, true);
        assert_eq!(
            llama_with_bos, fixture.expected_with_bos_token_ids,
            "fixture must match llama.cpp configured-BOS tokenizer output"
        );
        assert_eq!(
            ocelotl_with_bos, llama_with_bos,
            "Ocelotl Gemma4 configured-BOS tokenizer output must match llama.cpp"
        );
    }

    #[test]
    #[ignore = "requires Gemma4 GGUF plus OCELOTL_LLAMA_DEBUG_PATH or local-artifacts/llama_cpp/llama-debug.exe; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_prefill_logits_match_llama_cpp_debug() {
        let model_path = local_gemma4_gguf_path();
        assert!(
            model_path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            model_path.display()
        );
        let llama_debug = local_llama_debug_path();
        assert!(
            llama_debug.exists(),
            "missing llama-debug at {}; set OCELOTL_LLAMA_DEBUG_PATH or see docs/artifact-preparation.md",
            llama_debug.display()
        );

        let fixture = load_gemma4_logits_fixture();
        let tokenizer = load_gemma4_gguf_tokenizer(&model_path)
            .expect("local Gemma4 GGUF tokenizer must build");
        let tokens = tokenizer
            .encode_with_configured_bos(&fixture.input)
            .expect("Gemma4 GGUF tokenizer must encode logits fixture prompt");
        let token_ids: Vec<u32> = tokens.iter().map(|token| token.0).collect();
        assert_eq!(
            token_ids, fixture.token_ids,
            "Ocelotl tokenization must match the logits fixture before comparing logits"
        );

        let output_dir = unique_llama_debug_output_dir();
        let llama_logits =
            run_llama_debug_logits(&llama_debug, &model_path, &fixture.input, &output_dir);
        let _ = fs::remove_dir_all(&output_dir);

        let (_config, model) = load_text_projected_gemma4_model_with_native_attention(&model_path);
        let ocelotl_logits = prefill(&model, &tokens).expect("Gemma4 text prefill must run");
        assert_eq!(
            ocelotl_logits.len(),
            model.config().tokenizer_token_count,
            "Gemma4 prefill must return one final-position logit per token"
        );
        assert_eq!(
            llama_logits.len(),
            ocelotl_logits.len(),
            "llama.cpp and Ocelotl must expose the same Gemma4 final-logit vector length"
        );
        for token_id in &fixture.selected_logit_token_ids {
            assert!(
                (*token_id as usize) < llama_logits.len(),
                "selected fixture token id {token_id} must fit llama.cpp logits"
            );
        }

        let mut max_diff = 0.0_f32;
        let mut max_diff_token_id = 0_usize;
        let mut sum_abs_diff = 0.0_f64;
        let mut sum_sq_diff = 0.0_f64;
        let mut over_005 = 0_usize;
        let mut over_01 = 0_usize;
        let mut over_05 = 0_usize;
        let mut over_10 = 0_usize;
        for (token_id, (got, want)) in ocelotl_logits.iter().zip(llama_logits.iter()).enumerate() {
            let diff = (got - want).abs();
            sum_abs_diff += f64::from(diff);
            sum_sq_diff += f64::from(diff) * f64::from(diff);
            over_005 += usize::from(diff > 0.05);
            over_01 += usize::from(diff > 0.1);
            over_05 += usize::from(diff > 0.5);
            over_10 += usize::from(diff > 1.0);
            if diff > max_diff {
                max_diff = diff;
                max_diff_token_id = token_id;
            }
        }
        let ocelotl_argmax = ocelotl_logits
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .expect("Gemma4 logits must be non-empty");
        let llama_argmax = llama_logits
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .expect("llama.cpp logits must be non-empty");
        let mean_abs_diff = sum_abs_diff / ocelotl_logits.len() as f64;
        let root_mean_sq_diff = (sum_sq_diff / ocelotl_logits.len() as f64).sqrt();
        let top_ids = |values: &[f32], count: usize| {
            let mut ids: Vec<usize> = (0..values.len()).collect();
            ids.sort_unstable_by(|&left, &right| values[right].total_cmp(&values[left]));
            ids.truncate(count);
            ids
        };
        let ocelotl_top_20 = top_ids(&ocelotl_logits, 20);
        let llama_top_20 = top_ids(&llama_logits, 20);
        let top_20_overlap = ocelotl_top_20
            .iter()
            .filter(|token_id| llama_top_20.contains(token_id))
            .count();
        eprintln!(
            "Gemma4 final logits: max_diff_token={max_diff_token_id} max_diff={max_diff} mean_abs_diff={mean_abs_diff} rms_diff={root_mean_sq_diff} over_0.05={over_005} over_0.1={over_01} over_0.5={over_05} over_1.0={over_10} ocelotl_argmax={:?} llama_argmax={:?} top_20_overlap={top_20_overlap} ocelotl_top_20={ocelotl_top_20:?} llama_top_20={llama_top_20:?}",
            ocelotl_argmax, llama_argmax,
        );
        for token_id in &fixture.selected_logit_token_ids {
            let token_id = *token_id as usize;
            eprintln!(
                "Gemma4 selected logit {token_id}: ocelotl={} llama={} diff={}",
                ocelotl_logits[token_id],
                llama_logits[token_id],
                (ocelotl_logits[token_id] - llama_logits[token_id]).abs(),
            );
        }
        assert!(
            max_diff <= fixture.tolerance,
            "Gemma4 max logit diff at token {max_diff_token_id} is {max_diff}, exceeding tolerance {}",
            fixture.tolerance
        );
    }

    #[test]
    #[ignore = "requires Gemma4 GGUF plus OCELOTL_LLAMA_DEBUG_PATH or local-artifacts/llama_cpp/llama-debug.exe; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_late_tensor_summaries_match_llama_cpp_debug() {
        let model_path = local_gemma4_gguf_path();
        assert!(
            model_path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            model_path.display()
        );
        let llama_debug = local_llama_debug_path();
        assert!(
            llama_debug.exists(),
            "missing llama-debug at {}; set OCELOTL_LLAMA_DEBUG_PATH or see docs/artifact-preparation.md",
            llama_debug.display()
        );

        let fixture = load_gemma4_logits_fixture();
        let tokenizer = load_gemma4_gguf_tokenizer(&model_path)
            .expect("local Gemma4 GGUF tokenizer must build");
        let tokens = tokenizer
            .encode_with_configured_bos(&fixture.input)
            .expect("Gemma4 GGUF tokenizer must encode logits fixture prompt");
        let token_ids: Vec<u32> = tokens.iter().map(|token| token.0).collect();
        assert_eq!(
            token_ids, fixture.token_ids,
            "Ocelotl tokenization must match the logits fixture before comparing tensors"
        );

        let llama_tensors = run_llama_debug_tensor_summaries(
            &llama_debug,
            &model_path,
            &fixture.input,
            &["result_norm", "result_output"],
        );

        let (config, model) = load_text_projected_gemma4_model_with_native_attention(&model_path);
        let trace = model
            .prefill_with_trace(&tokens)
            .expect("Gemma4 text prefill trace must run");

        let llama_norm = llama_tensors
            .get("result_norm")
            .expect("llama-debug result_norm summary should exist");
        let ocelotl_norm = ocelotl_slice_for_llama_shape(
            "result_norm",
            &llama_norm.shape,
            &trace.result_norm,
            config.embedding_length,
        );
        assert_sum_close(
            "result_norm",
            sum_f32(ocelotl_norm),
            llama_norm.sum,
            fixture.tolerance,
        );

        let llama_output = llama_tensors
            .get("result_output")
            .expect("llama-debug result_output summary should exist");
        let output_element_count = shape_element_count(&llama_output.shape)
            .expect("llama-debug result_output shape element count must fit usize");
        assert_eq!(
            output_element_count,
            trace.result_output.len(),
            "llama-debug result_output shape {:?} must match Ocelotl result_output length {}",
            llama_output.shape,
            trace.result_output.len()
        );
        assert_sum_close(
            "result_output",
            sum_f32(&trace.result_output),
            llama_output.sum,
            fixture.tolerance,
        );
    }

    #[test]
    #[ignore = "requires Gemma4 GGUF plus OCELOTL_LLAMA_DEBUG_PATH or local-artifacts/llama_cpp/llama-debug.exe; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_layer_output_summaries_match_llama_cpp_debug() {
        let model_path = local_gemma4_gguf_path();
        assert!(
            model_path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            model_path.display()
        );
        let llama_debug = local_llama_debug_path();
        assert!(
            llama_debug.exists(),
            "missing llama-debug at {}; set OCELOTL_LLAMA_DEBUG_PATH or see docs/artifact-preparation.md",
            llama_debug.display()
        );

        let fixture = load_gemma4_logits_fixture();
        let tokenizer = load_gemma4_gguf_tokenizer(&model_path)
            .expect("local Gemma4 GGUF tokenizer must build");
        let tokens = tokenizer
            .encode_with_configured_bos(&fixture.input)
            .expect("Gemma4 GGUF tokenizer must encode logits fixture prompt");
        let token_ids: Vec<u32> = tokens.iter().map(|token| token.0).collect();
        assert_eq!(
            token_ids, fixture.token_ids,
            "Ocelotl tokenization must match the logits fixture before comparing tensors"
        );

        let (config, model) = load_text_projected_gemma4_model_with_native_attention(&model_path);

        let layer_names: Vec<String> = (0..config.block_count)
            .map(|layer_idx| format!("l_out-{layer_idx}"))
            .collect();
        let layer_name_refs: Vec<&str> = layer_names.iter().map(String::as_str).collect();
        let llama_layers = run_llama_debug_tensor_summaries(
            &llama_debug,
            &model_path,
            &fixture.input,
            &layer_name_refs,
        );

        let trace = model
            .prefill_with_trace(&tokens)
            .expect("Gemma4 text prefill trace must run");
        assert_eq!(
            trace.layer_outputs.len(),
            config.block_count,
            "Gemma4 trace must include one layer output per block"
        );

        let mut max_edge_diff = 0.0_f32;
        let mut max_edge_layer = 0_usize;
        let mut max_mean_sum_diff = 0.0_f32;
        let mut max_mean_sum_layer = 0_usize;
        for (layer_idx, layer_output) in trace.layer_outputs.iter().enumerate() {
            let name = &layer_names[layer_idx];
            let llama = llama_layers
                .get(name)
                .unwrap_or_else(|| panic!("llama-debug summary for {name} should exist"));
            let ocelotl = ocelotl_slice_for_llama_shape(
                name,
                &llama.shape,
                layer_output,
                config.embedding_length,
            );
            let element_count = shape_element_count(&llama.shape)
                .expect("llama-debug layer output shape must fit usize");
            let mean_sum_diff = (sum_f32(ocelotl) - llama.sum).abs() / element_count as f32;
            if mean_sum_diff > max_mean_sum_diff {
                max_mean_sum_diff = mean_sum_diff;
                max_mean_sum_layer = layer_idx;
            }
            let sample_indices = if llama.shape[0] > 6 {
                vec![
                    0,
                    1,
                    2,
                    llama.shape[0] - 3,
                    llama.shape[0] - 2,
                    llama.shape[0] - 1,
                ]
            } else {
                (0..llama.shape[0]).collect()
            };
            let layer_max_edge_diff = llama
                .edge_samples
                .iter()
                .enumerate()
                .flat_map(|(row, samples)| {
                    sample_indices
                        .iter()
                        .zip(samples)
                        .map(move |(&column, &want)| {
                            (ocelotl[row * llama.shape[0] + column] - want).abs()
                        })
                })
                .fold(0.0_f32, f32::max);
            if layer_max_edge_diff > max_edge_diff {
                max_edge_diff = layer_max_edge_diff;
                max_edge_layer = layer_idx;
            }
            eprintln!(
                "Gemma4 layer parity {name}: mean_sum_diff={mean_sum_diff} max_edge_diff={layer_max_edge_diff}"
            );
        }
        assert!(
            max_edge_diff <= fixture.tolerance && max_mean_sum_diff <= fixture.tolerance,
            "Gemma4 layer parity exceeds tolerance {}: max edge diff {max_edge_diff} at layer {max_edge_layer}; max mean sum diff {max_mean_sum_diff} at layer {max_mean_sum_layer}",
            fixture.tolerance,
        );
    }

    #[test]
    #[ignore = "requires Gemma4 GGUF plus OCELOTL_LLAMA_DEBUG_PATH or local-artifacts/llama_cpp/llama-debug.exe; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_layer0_substep_summaries_match_llama_cpp_debug() {
        let model_path = local_gemma4_gguf_path();
        assert!(
            model_path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            model_path.display()
        );
        let llama_debug = local_llama_debug_path();
        assert!(
            llama_debug.exists(),
            "missing llama-debug at {}; set OCELOTL_LLAMA_DEBUG_PATH or see docs/artifact-preparation.md",
            llama_debug.display()
        );

        let fixture = load_gemma4_logits_fixture();
        let tokenizer = load_gemma4_gguf_tokenizer(&model_path)
            .expect("local Gemma4 GGUF tokenizer must build");
        let tokens = tokenizer
            .encode_with_configured_bos(&fixture.input)
            .expect("Gemma4 GGUF tokenizer must encode logits fixture prompt");
        let token_ids: Vec<u32> = tokens.iter().map(|token| token.0).collect();
        assert_eq!(
            token_ids, fixture.token_ids,
            "Ocelotl tokenization must match the logits fixture before comparing tensors"
        );

        let comparisons = [
            ("inp_scaled", "inp_scaled"),
            ("attn_norm-0", "attn_norm-0"),
            ("Qcur-0", "Qcur-0"),
            ("Qcur_normed-0", "Qcur_normed-0"),
            ("Qcur_pos-0", "Qcur_pos-0"),
            ("Kcur-0", "Kcur-0"),
            ("Vcur-0", "Vcur-0"),
            ("Kcur_normed-0", "Kcur_normed-0"),
            ("Vcur_normed-0", "Vcur_normed-0"),
            ("Kcur_pos-0", "Kcur_pos-0"),
            ("kqv_out-0", "kqv_out-0"),
            // Pinned llama.cpp non-flash graph node for blk.0.attn_output.weight.
            ("node_38", "attn_output_proj-0"),
            ("attn_post_norm-0", "attn_post_norm-0"),
            ("attn_out-0", "attn_out-0"),
            ("ffn_norm-0", "ffn_norm-0"),
            ("ffn_out-0", "ffn_out-0"),
            ("ffn_post_norm-0", "ffn_post_norm-0"),
            ("pe_in-0", "pe_in-0"),
            ("per_layer_embd_out-0", "per_layer_embd_out-0"),
            ("l_out-0", "l_out-0"),
        ];
        let llama_names: Vec<&str> = comparisons
            .iter()
            .map(|(llama_name, _)| *llama_name)
            .collect();
        let llama_tensors = run_llama_debug_tensor_summaries(
            &llama_debug,
            &model_path,
            &fixture.input,
            &llama_names,
        );

        let (_config, model) = load_text_projected_gemma4_model_with_native_attention(&model_path);
        let trace = model
            .prefill_prefix_with_trace(&tokens, 1)
            .expect("Gemma4 layer-0 prefix trace must run");

        for (llama_name, ocelotl_name) in comparisons {
            let llama = llama_tensors
                .get(llama_name)
                .unwrap_or_else(|| panic!("llama-debug summary for {llama_name} should exist"));
            let ocelotl = trace
                .named_tensors
                .get(ocelotl_name)
                .unwrap_or_else(|| panic!("Ocelotl trace tensor {ocelotl_name} should exist"));
            let element_count = shape_element_count(&llama.shape).unwrap_or_else(|| {
                panic!(
                    "llama-debug tensor {llama_name} shape {:?} must fit usize",
                    llama.shape
                )
            });
            assert_eq!(
                element_count,
                ocelotl.len(),
                "llama-debug tensor {llama_name} shape {:?} must match Ocelotl tensor {ocelotl_name} length {}",
                llama.shape,
                ocelotl.len()
            );
            let uses_edge_samples = llama.shape.len() == 4
                && llama.shape[2..] == [1, 1]
                && !llama.edge_samples.is_empty();
            if uses_edge_samples {
                let mean_sum_diff = (sum_f32(ocelotl) - llama.sum).abs() / element_count as f32;
                let mut max_sample_diff = 0.0_f32;
                for (row, samples) in llama.edge_samples.iter().enumerate() {
                    let sample_indices = if llama.shape[0] > 6 {
                        vec![
                            0,
                            1,
                            2,
                            llama.shape[0] - 3,
                            llama.shape[0] - 2,
                            llama.shape[0] - 1,
                        ]
                    } else {
                        (0..llama.shape[0]).collect()
                    };
                    for (&column, &want) in sample_indices.iter().zip(samples) {
                        max_sample_diff = max_sample_diff
                            .max((ocelotl[row * llama.shape[0] + column] - want).abs());
                    }
                }
                eprintln!(
                    "Gemma4 parity {ocelotl_name} vs {llama_name}: mean_sum_diff={mean_sum_diff} max_edge_diff={max_sample_diff}"
                );
                assert_llama_debug_edge_samples_close(
                    ocelotl_name,
                    &llama.shape,
                    &llama.edge_samples,
                    ocelotl,
                    fixture.tolerance,
                );
                assert!(
                    mean_sum_diff <= fixture.tolerance,
                    "Gemma4 tensor {ocelotl_name} vs llama {llama_name} mean sum error {mean_sum_diff} exceeds tolerance {}; llama shape {:?}",
                    fixture.tolerance,
                    llama.shape
                );
                continue;
            }
            let got = sum_f32(ocelotl);
            let diff = (got - llama.sum).abs();
            assert!(
                diff <= fixture.tolerance,
                "Gemma4 tensor {ocelotl_name} vs llama {llama_name} sum: got {got}, llama.cpp {}, diff {diff} exceeds tolerance {}; llama shape {:?}",
                llama.sum,
                fixture.tolerance,
                llama.shape
            );
        }
    }

    #[test]
    #[ignore = "requires Gemma4 GGUF plus OCELOTL_LLAMA_DEBUG_PATH or local-artifacts/llama_cpp/llama-debug.exe; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_native_kquant_q8k_qcur_summary_matches_llama_cpp_debug() {
        let model_path = local_gemma4_gguf_path();
        assert!(
            model_path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            model_path.display()
        );
        let llama_debug = local_llama_debug_path();
        assert!(
            llama_debug.exists(),
            "missing llama-debug at {}; set OCELOTL_LLAMA_DEBUG_PATH or see docs/artifact-preparation.md",
            llama_debug.display()
        );

        let fixture = load_gemma4_logits_fixture();
        let tokenizer = load_gemma4_gguf_tokenizer(&model_path)
            .expect("local Gemma4 GGUF tokenizer must build");
        let tokens = tokenizer
            .encode_with_configured_bos(&fixture.input)
            .expect("Gemma4 GGUF tokenizer must encode logits fixture prompt");
        let token_ids: Vec<u32> = tokens.iter().map(|token| token.0).collect();
        assert_eq!(
            token_ids, fixture.token_ids,
            "Ocelotl tokenization must match the logits fixture before comparing tensors"
        );

        let llama_tensors = run_llama_debug_tensor_summaries(
            &llama_debug,
            &model_path,
            &fixture.input,
            &["Qcur-0"],
        );
        let llama_qcur = llama_tensors
            .get("Qcur-0")
            .expect("llama-debug Qcur-0 summary should exist");

        let (mut config, tensors) = load_gemma4_dequantized_tensors_from_gguf(&model_path)
            .expect("local Gemma4 GGUF tensors must load through explicit F32 dequantization");
        assert!(
            config.multimodal,
            "selected real Gemma4 artifact should still be recorded as multimodal"
        );
        config.multimodal = false;
        let weights = Gemma4TextWeights::from_loaded_tensors(&config, tensors)
            .expect("dequantized local Gemma4 tensors must map into text weights");
        let native_attn_q = load_gemma4_native_attn_q_projections_from_gguf(&model_path, &config)
            .expect("local Gemma4 native attn_q sidecars must load");
        let native_layer0 = native_attn_q[0]
            .as_ref()
            .expect("selected Gemma4 Q4_K_M artifact stores blk.0.attn_q.weight as native Q6_K");
        assert_eq!(
            native_layer0.kind,
            Gemma4NativeProjectionKind::Q6K,
            "selected Gemma4 Q4_K_M artifact stores blk.0.attn_q.weight as Q6_K"
        );
        let qcur_width = native_layer0.output_features;
        let model = Gemma4TextModel::with_kernel_backend_and_native_attn_q(
            config.clone(),
            weights,
            ocelotl_kernels::default_kernel_backend(),
            native_attn_q,
        )
        .expect("text-projected Gemma4 model with native attn_q must build");
        let trace = model
            .prefill_with_trace(&tokens)
            .expect("Gemma4 text prefill trace must run");
        let qcur = trace
            .named_tensors
            .get("Qcur-0")
            .expect("Ocelotl trace must include Qcur-0");
        let ocelotl_qcur =
            ocelotl_slice_for_llama_shape("Qcur-0", &llama_qcur.shape, qcur, qcur_width);

        assert_sum_close(
            "production native attn_q Qcur-0",
            sum_f32(ocelotl_qcur),
            llama_qcur.sum,
            fixture.tolerance,
        );
    }

    #[test]
    #[ignore = "requires Gemma4 GGUF; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_native_attention_sidecar_inventory() {
        let model_path = local_gemma4_gguf_path();
        assert!(
            model_path.exists(),
            "missing Gemma4 GGUF at {}; see docs/artifact-preparation.md",
            model_path.display()
        );

        let manifest = inspect_gguf(&model_path).expect("local Gemma4 GGUF manifest must load");
        let config =
            Gemma4Config::try_from(&manifest).expect("local Gemma4 GGUF config must map to Gemma4");
        let native_attention =
            load_gemma4_native_attention_projections_from_gguf(&model_path, &config)
                .expect("local Gemma4 native attention sidecar inventory must load");

        let tensor_type = |name: &str| {
            manifest
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .map(|tensor| tensor.tensor_type)
                .unwrap_or_else(|| panic!("local Gemma4 GGUF tensor {name} should exist"))
        };
        let q_type = tensor_type("blk.0.attn_q.weight");
        let k_type = tensor_type("blk.0.attn_k.weight");
        let v_type = tensor_type("blk.0.attn_v.weight");
        let o_type = tensor_type("blk.0.attn_output.weight");
        let q_kind = native_attention.attn_q[0].as_ref().map(|p| &p.kind);
        let k_kind = native_attention.attn_k[0].as_ref().map(|p| &p.kind);
        let v_kind = native_attention.attn_v[0].as_ref().map(|p| &p.kind);
        let o_kind = native_attention.attn_o[0].as_ref().map(|p| &p.kind);
        println!(
            "Gemma4 layer0 native attention sidecars: q={q_kind:?}/{q_type:?} k={k_kind:?}/{k_type:?} v={v_kind:?}/{v_type:?} o={o_kind:?}/{o_type:?}"
        );
        // unsloth's Q4_K_M mixes types differently from the superseded
        // bartowski upload (which had Q6_K/Q5_K/Q6_K/Q5_K here).
        assert_eq!(
            q_kind,
            Some(&Gemma4NativeProjectionKind::Q4K),
            "selected Gemma4 Q4_K_M artifact should expose blk.0.attn_q.weight as native Q4_K"
        );
        assert_eq!(
            k_kind,
            Some(&Gemma4NativeProjectionKind::Q4K),
            "selected Gemma4 Q4_K_M artifact should expose blk.0.attn_k.weight as native Q4_K"
        );
        assert_eq!(
            v_kind,
            Some(&Gemma4NativeProjectionKind::Q6K),
            "selected Gemma4 Q4_K_M artifact should expose blk.0.attn_v.weight as native Q6_K"
        );
        assert_eq!(
            o_kind,
            Some(&Gemma4NativeProjectionKind::Q4K),
            "selected Gemma4 Q4_K_M artifact should expose blk.0.attn_output.weight as native Q4_K"
        );
    }

    /// The pinned Gemma4 artifact a gate run judges. Each has its own measured
    /// fixtures (noise floor, confident disagreement, regression lock), and a
    /// run reads the quant from the model file itself, so no switch can pair
    /// a model with another artifact's fixtures.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum GateQuant {
        Q4KM,
        Q8_0,
    }

    impl GateQuant {
        const ALL: [GateQuant; 2] = [GateQuant::Q4KM, GateQuant::Q8_0];

        fn label(self) -> &'static str {
            match self {
                GateQuant::Q4KM => "q4_k_m",
                GateQuant::Q8_0 => "q8_0",
            }
        }

        /// The upload's file name, as `llama_cpp_reference.json` pins it.
        fn artifact(self) -> &'static str {
            match self {
                GateQuant::Q4KM => "gemma-4-E4B-it-Q4_K_M.gguf",
                GateQuant::Q8_0 => "gemma-4-E4B-it-Q8_0.gguf",
            }
        }

        /// From the GGUF's own `general.file_type`.
        fn of_model(model_path: &Path) -> Self {
            let manifest = inspect_gguf(model_path).expect("local Gemma4 GGUF must inspect");
            let config =
                Gemma4Config::try_from(&manifest).expect("local Gemma4 GGUF config must parse");
            match config.quantization {
                Gemma4Quantization::Q4KM => GateQuant::Q4KM,
                Gemma4Quantization::Q8_0 => GateQuant::Q8_0,
                other => panic!(
                    "{} is {other:?}: no Gemma4 gate fixtures for it",
                    model_path.display()
                ),
            }
        }
    }

    /// `fixtures/gemma4/<kind>_<quant>.json`. Refuses a fixture measured on
    /// another artifact than the quant's own.
    fn load_gate_fixture(kind: &str, quant: GateQuant) -> serde_json::Value {
        let file = format!("{kind}_{}.json", quant.label());
        load_gate_fixture_file(&file, quant)
    }

    fn load_gate_fixture_file(file: &str, quant: GateQuant) -> serde_json::Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("gemma4")
            .join(file);
        let fixture: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(&path).unwrap_or_else(|err| panic!("{file} must read: {err}")),
        )
        .unwrap_or_else(|err| panic!("{file} must parse: {err}"));
        let measured_on = fixture
            .get("model")
            .or_else(|| fixture.get("artifact"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("{file} must name the artifact it was measured on"));
        assert_eq!(
            measured_on,
            quant.artifact(),
            "{file} was measured on {measured_on}; refusing it for a {} run",
            quant.label()
        );
        fixture
    }

    #[test]
    fn confident_disagreement_fixtures_follow_their_rule() {
        for quant in GateQuant::ALL {
            confident_disagreement_fixture_follows_its_rule(quant);
        }
    }

    fn confident_disagreement_fixture_follows_its_rule(quant: GateQuant) {
        let fixture = load_gate_fixture("confident_disagreement", quant);
        let floor = load_gate_fixture("noise_floor", quant);
        assert_eq!(fixture["scored_tokens"], floor["scored_tokens"]);
        // The stored records reproduce llama.cpp's printed CUDA top-1 rate.
        let from_records = fixture["cuda_top1_agreement_pct_from_stored_records"]
            .as_f64()
            .unwrap();
        let printed = fixture_f64(&floor, "/cuda_vs_cpu/top1_agreement_pct");
        assert!(
            (from_records - printed).abs() < 5e-4,
            "{from_records} vs {printed}"
        );
        let c = fixture["cuda_disagreements"].as_u64().unwrap() as f64;
        let tokens = fixture["scored_tokens"].as_u64().unwrap() as f64;
        assert!(
            (100.0 * (1.0 - c / tokens) - from_records).abs() < 1e-9,
            "cuda_disagreements must be the count behind the agreement rate"
        );
        let thresholds = fixture["thresholds"].as_array().unwrap();
        let percentiles: Vec<u64> = thresholds
            .iter()
            .map(|t| t["percentile"].as_u64().unwrap())
            .collect();
        assert_eq!(
            percentiles,
            confident::GRID_PERCENTILES.map(u64::from).to_vec()
        );
        let mut previous = 0.0;
        for t in thresholds {
            let x = t["cpu_lead_nats"].as_f64().unwrap();
            assert!(x > previous, "thresholds rise with the percentile");
            previous = x;
            let c = t["cuda_count"].as_u64().unwrap() as usize;
            assert_eq!(t["allowed"].as_f64().unwrap(), confident::allowed(c));
        }
    }

    fn fixture_f64(value: &serde_json::Value, pointer: &str) -> f64 {
        value
            .pointer(pointer)
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("noise floor fixture must have number {pointer}"))
    }

    fn local_gemma4_kld_base_path() -> PathBuf {
        std::env::var("OCELOTL_GEMMA4_KLD_BASE_PATH")
            .map(PathBuf::from)
            .expect("set OCELOTL_GEMMA4_KLD_BASE_PATH to the llama.cpp CPU --kl-divergence-base file; see docs/artifact-preparation.md")
    }

    /// Builds `fixtures/gemma4/confident_disagreement_<quant>.json` from the
    /// llama.cpp CPU base file and a llama.cpp CUDA base file written over the
    /// same corpus (`llama-perplexity -ngl 99 --kl-divergence-base`), for the
    /// quant of the model at `OCELOTL_GEMMA4_GGUF_PATH`. Nothing in it comes
    /// from ocelotl.
    #[test]
    #[ignore = "requires the llama.cpp CPU and CUDA KLD base files; see docs/artifact-preparation.md"]
    fn local_confident_disagreement_thresholds_from_llama_cpp_cuda() {
        let cuda_path = std::env::var("OCELOTL_GEMMA4_KLD_CUDA_BASE_PATH")
            .map(PathBuf::from)
            .expect("set OCELOTL_GEMMA4_KLD_CUDA_BASE_PATH to the llama.cpp CUDA base file");
        let mut cpu = kld::KldBaseReader::open(&local_gemma4_kld_base_path()).expect("CPU base");
        let mut cuda = kld::KldBaseReader::open(&cuda_path).expect("CUDA base");
        let header = cpu.header().clone();
        let cuda_header = cuda.header().clone();
        assert_eq!(
            (header.n_ctx, header.n_vocab, header.n_chunk),
            (cuda_header.n_ctx, cuda_header.n_vocab, cuda_header.n_chunk),
            "the two base files must cover the same corpus"
        );
        assert_eq!(
            header.tokens, cuda_header.tokens,
            "same tokens on both backends"
        );
        let record_len = header.record_len();
        let mut positions = 0_usize;
        let mut flip_leads = Vec::new();
        while let Some(cpu_chunk) = cpu.next_chunk().expect("CPU chunk") {
            let cuda_chunk = cuda.next_chunk().expect("CUDA chunk").expect("CUDA chunk");
            for (c, g) in cpu_chunk
                .chunks_exact(record_len)
                .zip(cuda_chunk.chunks_exact(record_len))
            {
                positions += 1;
                let (cpu_top, cpu_lead) = confident::record_top1_lead(c, header.n_vocab);
                let (cuda_top, _) = confident::record_top1_lead(g, header.n_vocab);
                if cpu_top != cuda_top {
                    flip_leads.push(cpu_lead);
                }
            }
        }
        assert!(cuda.next_chunk().expect("CUDA end").is_none());
        let quant = GateQuant::of_model(&local_gemma4_gguf_path());
        let floor = load_gate_fixture("noise_floor", quant);
        assert_eq!(
            positions as u64,
            floor["scored_tokens"].as_u64().unwrap(),
            "every scored position, once"
        );
        let same_top_pct = 100.0 * (positions - flip_leads.len()) as f64 / positions as f64;
        let thresholds = confident::thresholds_from_cuda(&flip_leads);
        let max_flipped_lead = flip_leads.iter().copied().fold(0.0_f64, f64::max);
        let fixture = serde_json::json!({
            "fixture_version": 1,
            "name": format!("gemma4_{}_confident_disagreement", quant.label()),
            "model": quant.artifact(),
            "source": format!("llama.cpp b11606 CPU --kl-divergence-base (reference) and CUDA 13.4 -ngl 99 --kl-divergence-base, same corpus, chunks and settings as noise_floor_{}.json; top-1 and lead read from the stored 16-bit log-probabilities", quant.label()),
            "rule": "At each threshold X, the judged backend's count of positions where its top-1 differs from llama.cpp CPU's and CPU's top-1 lead exceeds X must be at most cuda_count + 2*sqrt(cuda_count). X is a percentile of CPU's lead over the positions where llama.cpp CUDA's top-1 differs. The percentile grid and the 2-sigma margin are chosen, not measured.",
            "scored_tokens": positions,
            "cuda_disagreements": flip_leads.len(),
            "cuda_top1_agreement_pct_from_stored_records": same_top_pct,
            "cuda_max_flipped_lead_nats_information_only": max_flipped_lead,
            "thresholds": thresholds.iter().map(|t| serde_json::json!({
                "percentile": t.percentile,
                "cpu_lead_nats": t.lead_nats,
                "cuda_count": t.cuda_count,
                "allowed": t.allowed,
            })).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&fixture).unwrap();
        eprintln!("{text}");
        eprintln!(
            "CUDA top-1 agreement from stored records {same_top_pct:.3}%, llama.cpp printed {:.3}%",
            fixture_f64(&floor, "/cuda_vs_cpu/top1_agreement_pct")
        );
        if let Ok(out) = std::env::var("OCELOTL_GEMMA4_CONFIDENT_FIXTURE_OUT") {
            fs::write(out, text + "\n").expect("fixture must write");
        }
    }

    /// llama.cpp CUDA scored against llama.cpp CPU with the same scoring code
    /// ocelotl is judged by, per chunk: CUDA's stored log-probabilities stand
    /// in for its logits. Gives a like-for-like noise reference for a partial
    /// run (chunk 1 is an easier stretch than the whole corpus), and its
    /// all-chunk numbers check the method against llama.cpp's printed ones.
    #[test]
    #[ignore = "requires the llama.cpp CPU and CUDA KLD base files; see docs/artifact-preparation.md"]
    fn local_llama_cpp_cuda_kld_per_chunk_from_base_files() {
        let cuda_path = std::env::var("OCELOTL_GEMMA4_KLD_CUDA_BASE_PATH")
            .map(PathBuf::from)
            .expect("set OCELOTL_GEMMA4_KLD_CUDA_BASE_PATH to the llama.cpp CUDA base file");
        let mut cpu = kld::KldBaseReader::open(&local_gemma4_kld_base_path()).expect("CPU base");
        let mut cuda = kld::KldBaseReader::open(&cuda_path).expect("CUDA base");
        let header = cpu.header().clone();
        assert_eq!(header.tokens, cuda.header().tokens, "same corpus");
        let (record_len, vocab, first) = (
            header.record_len(),
            header.n_vocab,
            header.first_scored_position(),
        );
        let mut all = Vec::new();
        let mut chunk = 0;
        while let Some(cpu_chunk) = cpu.next_chunk().expect("CPU chunk") {
            let cuda_chunk = cuda.next_chunk().expect("CUDA chunk").expect("CUDA chunk");
            let tokens = header.chunk_tokens(chunk);
            let mut scores = Vec::new();
            for (row, (c, g)) in cpu_chunk
                .chunks_exact(record_len)
                .zip(cuda_chunk.chunks_exact(record_len))
                .enumerate()
            {
                let logprobs = kld::decode_base_record(g, vocab);
                let target = tokens[first + row + 1] as usize;
                scores.push(kld::score_token(&logprobs, c, target));
            }
            let s = kld::summarize(&scores);
            eprintln!(
                "CUDA chunk {:2}: mean KLD {:.6}  p99 {:.6}  max {:.6}  top-1 {:.3}%",
                chunk + 1,
                s.mean_kld,
                s.p99_kld,
                s.max_kld,
                100.0 * s.same_top
            );
            all.extend(scores);
            chunk += 1;
        }
        let s = kld::summarize(&all);
        eprintln!(
            "CUDA all {chunk} chunks: mean KLD {:.6}  p99 {:.6}  max {:.6}  top-1 {:.3}%",
            s.mean_kld,
            s.p99_kld,
            s.max_kld,
            100.0 * s.same_top
        );
    }

    #[test]
    fn noise_floor_fixtures_name_their_gate_metrics() {
        for quant in GateQuant::ALL {
            noise_floor_fixture_names_its_gate_metrics(quant);
        }
    }

    fn noise_floor_fixture_names_its_gate_metrics(quant: GateQuant) {
        let floor = load_gate_fixture("noise_floor", quant);
        assert_eq!(floor["scored_tokens"], 16 * (1024 - 1 - 512));
        for metric in ["mean_kld", "p99_kld", "max_kld", "top1_agreement_pct"] {
            let cuda = fixture_f64(&floor, &format!("/cuda_vs_cpu/{metric}"));
            let control = fixture_f64(&floor, &format!("/cpu_vs_cpu_control/{metric}"));
            if metric == "top1_agreement_pct" {
                assert!(
                    cuda < control,
                    "{metric}: noise pair must be worse than the control"
                );
            } else {
                assert!(
                    cuda > control,
                    "{metric}: noise pair must be worse than the control"
                );
            }
        }
    }

    /// Opt-in layer trace: prefill the token ids in `OCELOTL_GEMMA4_TRACE_TOKENS`
    /// (little-endian u32) and write every traced tensor to
    /// `OCELOTL_GEMMA4_TRACE_DIR/<name>.f32` as `int64 ne[4]` then f32 values,
    /// row-major `[token][width]` (ne0 = width), the layout of the llama.cpp
    /// side's dump so the two compare element by element.
    #[test]
    #[ignore = "requires a Gemma4 GGUF, OCELOTL_GEMMA4_TRACE_TOKENS and OCELOTL_GEMMA4_TRACE_DIR"]
    fn local_gemma4_trace_dump() {
        let tokens_path = std::env::var("OCELOTL_GEMMA4_TRACE_TOKENS").expect("trace tokens");
        let dir = PathBuf::from(std::env::var("OCELOTL_GEMMA4_TRACE_DIR").expect("trace dir"));
        std::fs::create_dir_all(&dir).expect("trace dir");
        let raw = std::fs::read(tokens_path).expect("token file");
        let tokens: Vec<TokenId> = raw
            .chunks_exact(4)
            .map(|b| TokenId(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect();
        let (_, model) =
            load_text_projected_gemma4_model_with_native_attention(&local_gemma4_gguf_path());
        let trace = model.prefill_with_trace(&tokens).expect("traced prefill");
        let write = |name: &str, values: &[f32]| {
            let width = values.len() / tokens.len();
            assert_eq!(
                width * tokens.len(),
                values.len(),
                "{name}: not [token][width]"
            );
            let mut bytes = Vec::with_capacity(32 + values.len() * 4);
            for ne in [width as i64, tokens.len() as i64, 1, 1] {
                bytes.extend_from_slice(&ne.to_le_bytes());
            }
            for v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(dir.join(format!("{name}.f32")), bytes).expect("write tensor");
        };
        for (name, values) in &trace.named_tensors {
            write(name, values);
        }
        for (layer, values) in trace.layer_outputs.iter().enumerate() {
            write(&format!("layer_output-{layer}"), values);
        }
        write("result_norm", &trace.result_norm);
        println!(
            "trace: {} tokens, {} named tensors, {} layer outputs",
            tokens.len(),
            trace.named_tensors.len(),
            trace.layer_outputs.len()
        );
    }

    /// The decoder reads llama.cpp's base file the way llama.cpp does: the
    /// perplexity it decodes from the stored log-probs equals the
    /// `Mean PPL(base)` llama.cpp printed for the same file.
    #[test]
    #[ignore = "requires OCELOTL_GEMMA4_KLD_BASE_PATH (4.3 GB, from tools/gemma4-noise-floor.ps1) and its model at OCELOTL_GEMMA4_GGUF_PATH"]
    fn local_kld_base_decodes_to_llama_cpp_mean_ppl_base() {
        let floor = load_gate_fixture(
            "noise_floor",
            GateQuant::of_model(&local_gemma4_gguf_path()),
        );
        let mut reader = kld::KldBaseReader::open(&local_gemma4_kld_base_path())
            .expect("kld base file must open");
        let header = reader.header().clone();
        assert_eq!(header.n_ctx, 1024);
        assert_eq!(header.n_chunk, 16);
        let first = header.first_scored_position();
        let record_len = header.record_len();
        let mut nll_sum = 0.0_f64;
        let mut count = 0_usize;
        let mut chunk = 0;
        while let Some(records) = reader.next_chunk().expect("kld chunk must read") {
            let tokens = header.chunk_tokens(chunk);
            for (row, record) in records.chunks_exact(record_len).enumerate() {
                let target = tokens[first + row + 1] as usize;
                nll_sum += kld::base_nll(record, target);
                count += 1;
            }
            chunk += 1;
        }
        assert_eq!(count, floor["scored_tokens"].as_u64().unwrap() as usize);
        let ppl_base = (nll_sum / count as f64).exp();
        let expected = fixture_f64(&floor, "/base_file/mean_ppl_base");
        assert!(
            (ppl_base - expected).abs() < 5.0e-6 * expected,
            "decoded Mean PPL(base) {ppl_base} != llama.cpp {expected}"
        );
    }

    /// Ocelotl's logits on the corpus, scored against llama.cpp CPU, must be
    /// no further from it than llama.cpp CUDA is (the noise pair).
    #[test]
    #[ignore = "requires a pinned Gemma4 GGUF plus its OCELOTL_GEMMA4_KLD_BASE_PATH; see docs/artifact-preparation.md"]
    fn local_gemma4_kld_against_llama_cpp_cpu_is_within_the_cuda_noise_floor() {
        let (_, model) =
            load_text_projected_gemma4_model_with_native_attention(&local_gemma4_gguf_path());
        let threads = model
            .kernel_backend()
            .cpu_thread_pool()
            .map_or(1, |p| p.current_num_threads());
        judge_logits_against_llama_cpp_cpu(
            serde_json::json!({ "backend": "cpu", "threads": threads }),
            |tokens, first| {
                model
                    .prefill_logits_from(tokens, first)
                    .expect("Gemma4 prefill over the chunk must run")
            },
        );
    }

    /// The same gate, limits included, on the GPU model. The layer check
    /// (`crates/models/tests/gemma4_device_layers.rs`) must pass first: this
    /// gate let a 10% error in one layer's attention through.
    #[cfg(any(
        feature = "cubecl-wgpu",
        feature = "cubecl-cuda",
        feature = "cubecl-hip"
    ))]
    #[test]
    #[ignore = "requires a GPU, a pinned Gemma4 GGUF and its OCELOTL_GEMMA4_KLD_BASE_PATH; see docs/artifact-preparation.md"]
    fn local_gemma4_gpu_kld_against_llama_cpp_cpu_is_within_the_cuda_noise_floor() {
        use ocelotl_models::gemma::gemma4::device::Gemma4DeviceModel;

        let (_, model) =
            load_text_projected_gemma4_model_with_native_attention(&local_gemma4_gguf_path());
        let started = std::time::Instant::now();
        let backend = ocelotl_kernels::CubeClKernelBackend::new_gpu(0);
        let model = Gemma4DeviceModel::place(model, backend).expect("weights must place");
        eprintln!("placed in {:.1}s", started.elapsed().as_secs_f64());
        judge_logits_against_llama_cpp_cpu(
            serde_json::json!({ "backend": "gpu" }),
            |tokens, first| {
                model
                    .prefill_logits_from(tokens, first)
                    .expect("Gemma4 GPU prefill over the chunk must run")
            },
        );
    }

    /// Score `forward`'s logits for every chunk of the corpus and hold them to
    /// the gate. `forward(tokens, first)` returns the logits of positions
    /// `first..tokens.len()`.
    fn judge_logits_against_llama_cpp_cpu(
        run: serde_json::Value,
        forward: impl Fn(&[TokenId], usize) -> Vec<f32>,
    ) {
        let model_path = local_gemma4_gguf_path();
        let quant = GateQuant::of_model(&model_path);
        eprintln!("gate: {} against its own fixtures", quant.artifact());
        let floor = load_gate_fixture("noise_floor", quant);
        let metadata = inspect_gguf_tokenizer(&model_path).expect("tokenizer metadata must read");
        let bos = metadata.bos_token_id.expect("Gemma4 declares a BOS token");
        assert_eq!(
            metadata.add_bos_token,
            Some(true),
            "llama.cpp replaces each chunk's first token with BOS only when add_bos is set"
        );

        let mut reader = kld::KldBaseReader::open(&local_gemma4_kld_base_path())
            .expect("kld base file must open");
        let header = reader.header().clone();
        assert_eq!(
            header.tokens[0], bos,
            "llama.cpp tokenized the corpus with BOS"
        );
        let manifest = inspect_gguf(&model_path).expect("local Gemma4 GGUF must inspect");
        let config = Gemma4Config::try_from(&manifest).expect("Gemma4 config must parse");
        assert_eq!(config.tokenizer_token_count, header.n_vocab);

        let first = header.first_scored_position();
        let scored = header.scored_per_chunk();
        let record_len = header.record_len();
        let vocab = header.n_vocab;
        let chunk_limit = std::env::var("OCELOTL_GEMMA4_KLD_CHUNKS")
            .ok()
            .map(|v| {
                v.parse::<usize>()
                    .expect("OCELOTL_GEMMA4_KLD_CHUNKS must be a count")
            })
            .unwrap_or(header.n_chunk);
        let mut scores = Vec::with_capacity(header.n_chunk * scored);
        let mut fingerprints = Vec::new();
        // CPU's top-1 lead at every position where ocelotl's top-1 differs.
        let mut flip_leads = Vec::new();
        let mut positions_csv =
            String::from("chunk,position,target,cpu_top1,cpu_lead_nats,ocelotl_top1,kld\n");
        let mut chunk = 0;
        while chunk < chunk_limit {
            let Some(records) = reader.next_chunk().expect("kld chunk must read") else {
                break;
            };
            let started = std::time::Instant::now();
            let chunk_tokens = header.chunk_tokens(chunk);
            let mut tokens: Vec<TokenId> = chunk_tokens.iter().map(|&t| TokenId(t)).collect();
            tokens[0] = TokenId(bos);
            let logits = forward(&tokens, first);
            let forward_seconds = started.elapsed().as_secs_f64();
            for (row, record) in records.chunks_exact(record_len).enumerate() {
                let target = chunk_tokens[first + row + 1] as usize;
                let row_logits = &logits[row * vocab..(row + 1) * vocab];
                let score = kld::score_token(row_logits, record, target);
                let (cpu_top, cpu_lead) = confident::record_top1_lead(record, vocab);
                if !score.same_top {
                    flip_leads.push(cpu_lead);
                }
                positions_csv.push_str(&format!(
                    "{chunk},{},{target},{cpu_top},{cpu_lead},{},{}\n",
                    first + row,
                    argmax_first(row_logits),
                    score.kld
                ));
                scores.push(score);
            }
            let so_far = kld::summarize(&scores);
            let fingerprint = logits_fingerprint(&logits);
            fingerprints.push(format!("{fingerprint:016x}"));
            eprintln!(
                "chunk {:2}/{}: {:.3}s  logits fnv1a64 {fingerprint:016x}  mean KLD {:.6}  max KLD {:.6}  top-1 {:.3}%  PPL {:.4}",
                chunk + 1,
                header.n_chunk,
                forward_seconds,
                so_far.mean_kld,
                so_far.max_kld,
                100.0 * so_far.same_top,
                so_far.ppl
            );
            chunk += 1;
        }

        let s = kld::summarize(&scores);
        if let Ok(path) = std::env::var("OCELOTL_GEMMA4_KLD_POSITIONS") {
            fs::write(&path, &positions_csv).expect("per-position data must write");
        }
        let confident_fixture = load_gate_fixture("confident_disagreement", quant);
        let verdict = judge_gate(quant, &s, &flip_leads);
        let report = serde_json::json!({
            "model": quant.artifact(),
            "chunks": chunk,
            "run": run,
            "logits_fnv1a64": fingerprints,
            "scored_tokens": s.count,
            "mean_kld": s.mean_kld,
            "median_kld": s.median_kld,
            "p99_kld": s.p99_kld,
            "p999_kld": s.p999_kld,
            "max_kld": s.max_kld,
            "top1_agreement_pct": 100.0 * s.same_top,
            "mean_ppl": s.ppl,
            "mean_ppl_base": s.ppl_base,
            "confident_disagreement": verdict.confident_rows,
            "ocelotl_disagreements": flip_leads.len(),
            "cuda_disagreements": verdict.cuda_disagreements,
            "allowed_disagreements": verdict.allowed_disagreements,
            "ocelotl_max_flipped_lead_nats_information_only":
                flip_leads.iter().copied().fold(0.0_f64, f64::max),
            "cuda_max_flipped_lead_nats_information_only":
                confident_fixture["cuda_max_flipped_lead_nats_information_only"],
        });
        eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
        if let Ok(path) = std::env::var("OCELOTL_GEMMA4_KLD_REPORT") {
            fs::write(&path, serde_json::to_string_pretty(&report).unwrap())
                .expect("KLD report must write");
        }

        assert_eq!(
            s.count,
            floor["scored_tokens"].as_u64().unwrap() as usize,
            "the gate is defined on the whole corpus; OCELOTL_GEMMA4_KLD_CHUNKS is for diagnosis only"
        );
        assert!(
            verdict.failures.is_empty(),
            "outside the llama.cpp noise floor: {:?}",
            verdict.failures
        );
    }

    struct GateVerdict {
        confident_rows: Vec<serde_json::Value>,
        cuda_disagreements: usize,
        allowed_disagreements: f64,
        failures: Vec<String>,
    }

    /// The whole gate's verdict on one run, for the live gate and for
    /// re-scoring a saved one. `flip_leads` holds CPU's top-1 lead at every
    /// position where ocelotl's top-1 differs, so its length is ocelotl's
    /// top-1 disagreement count.
    fn judge_gate(quant: GateQuant, s: &kld::KldSummary, flip_leads: &[f64]) -> GateVerdict {
        let floor = load_gate_fixture("noise_floor", quant);
        let confident_fixture = load_gate_fixture("confident_disagreement", quant);
        let mut failures = Vec::new();
        for (metric, value) in [
            ("mean_kld", s.mean_kld),
            ("p99_kld", s.p99_kld),
            ("max_kld", s.max_kld),
        ] {
            let cuda = fixture_f64(&floor, &format!("/cuda_vs_cpu/{metric}"));
            if value > cuda {
                failures.push(format!("{metric} {value:.6} > noise pair {cuda:.6}"));
            }
        }
        // Top-1: a disagreement count, with the confident rule's own margin.
        let cuda_disagreements = confident_fixture["cuda_disagreements"]
            .as_u64()
            .expect("cuda_disagreements") as usize;
        let allowed_disagreements = confident::allowed(cuda_disagreements);
        if flip_leads.len() as f64 > allowed_disagreements {
            failures.push(format!(
                "top-1 disagreements: {} > allowed {allowed_disagreements:.1} (CUDA {cuda_disagreements})",
                flip_leads.len()
            ));
        }
        let mut confident_rows = Vec::new();
        for t in confident_fixture["thresholds"]
            .as_array()
            .expect("thresholds")
        {
            let x = t["cpu_lead_nats"].as_f64().expect("cpu_lead_nats");
            let allowed = t["allowed"].as_f64().expect("allowed");
            let count = confident::count_above(flip_leads, x);
            let within = count as f64 <= allowed;
            if !within {
                failures.push(format!(
                    "confident disagreements above p{} ({x:.4} nats): {count} > allowed {allowed:.1} (CUDA {})",
                    t["percentile"], t["cuda_count"]
                ));
            }
            confident_rows.push(serde_json::json!({
                "percentile": t["percentile"],
                "cpu_lead_nats": x,
                "ocelotl_count": count,
                "cuda_count": t["cuda_count"],
                "allowed": allowed,
                "within": within,
            }));
        }
        GateVerdict {
            confident_rows,
            cuda_disagreements,
            allowed_disagreements,
            failures,
        }
    }

    /// Top-1 disagreements are allowed up to CUDA's count for the same upload
    /// plus two counting standard deviations, and no further: the last
    /// allowed count passes and the next one fails, per upload.
    #[test]
    fn top1_rule_allows_cudas_count_plus_two_sigma_per_upload() {
        for (quant, last_allowed) in [(GateQuant::Q4KM, 564), (GateQuant::Q8_0, 229)] {
            let perfect_kld = kld::summarize(&[kld::TokenScore {
                kld: 0.0,
                same_top: true,
                nll: 0.0,
                nll_base: 0.0,
            }]);
            // Zero leads: no disagreement is a confident one.
            let at = judge_gate(quant, &perfect_kld, &vec![0.0; last_allowed]);
            assert!(
                at.failures.is_empty(),
                "{quant:?}: {last_allowed} disagreements must pass: {:?}",
                at.failures
            );
            let over = judge_gate(quant, &perfect_kld, &vec![0.0; last_allowed + 1]);
            assert!(
                over.failures.len() == 1 && over.failures[0].starts_with("top-1 disagreements:"),
                "{quant:?}: {} disagreements must fail on top-1 alone: {:?}",
                last_allowed + 1,
                over.failures
            );
        }
    }

    /// Judges a finished gate run again from its saved report and
    /// per-position CSV, without the model: for a change to the rules, not to
    /// the numbers. Every gated statistic is recomputed from the CSV and must
    /// equal the report's.
    #[test]
    #[ignore = "requires OCELOTL_GEMMA4_KLD_REPORT and OCELOTL_GEMMA4_KLD_POSITIONS from a finished gate run"]
    fn local_gemma4_rescore_saved_gate_run() {
        let read = |var: &str| {
            let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
            fs::read_to_string(&path).unwrap_or_else(|err| panic!("{path}: {err}"))
        };
        let report: serde_json::Value =
            serde_json::from_str(&read("OCELOTL_GEMMA4_KLD_REPORT")).expect("report must parse");
        let quant = GateQuant::ALL
            .into_iter()
            .find(|q| report["model"] == q.artifact())
            .expect("the report names a pinned upload");
        let mut scores = Vec::new();
        let mut flip_leads = Vec::new();
        for line in read("OCELOTL_GEMMA4_KLD_POSITIONS").lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            assert_eq!(f.len(), 7, "{line}");
            let same_top = f[3] == f[5];
            if !same_top {
                flip_leads.push(f[4].parse::<f64>().expect("cpu_lead_nats"));
            }
            scores.push(kld::TokenScore {
                kld: f[6].parse().expect("kld"),
                same_top,
                nll: 0.0,
                nll_base: 0.0,
            });
        }
        let s = kld::summarize(&scores);
        let floor = load_gate_fixture("noise_floor", quant);
        assert_eq!(s.count as u64, floor["scored_tokens"].as_u64().unwrap());
        assert_eq!(report["ocelotl_disagreements"], flip_leads.len());
        for (metric, value) in [
            ("mean_kld", s.mean_kld),
            ("p99_kld", s.p99_kld),
            ("max_kld", s.max_kld),
            ("top1_agreement_pct", 100.0 * s.same_top),
        ] {
            let saved = report[metric].as_f64().expect("report metric");
            assert!(
                (value - saved).abs() <= 1.0e-12 * saved.abs(),
                "{metric}: {value} from the CSV, {saved} in the report"
            );
        }
        let verdict = judge_gate(quant, &s, &flip_leads);
        eprintln!(
            "re-scored {}: mean {:.6} p99 {:.6} max {:.6} top-1 {:.3}%, {} disagreements, allowed {:.1} (CUDA {}); confident {}; failures {:?}",
            quant.artifact(),
            s.mean_kld,
            s.p99_kld,
            s.max_kld,
            100.0 * s.same_top,
            flip_leads.len(),
            verdict.allowed_disagreements,
            verdict.cuda_disagreements,
            serde_json::json!(verdict.confident_rows),
            verdict.failures
        );
        assert!(
            verdict.failures.is_empty(),
            "outside the llama.cpp noise floor: {:?}",
            verdict.failures
        );
    }

    /// First index where the two token streams differ; a stream that ends
    /// early differs at its end.
    fn first_divergence(ocelotl: &[u32], reference: &[u32]) -> Option<usize> {
        let shared = ocelotl.len().min(reference.len());
        (0..shared)
            .find(|&i| ocelotl[i] != reference[i])
            .or((ocelotl.len() != reference.len()).then_some(shared))
    }

    /// Ocelotl may diverge from llama.cpp CPU no earlier than llama.cpp CUDA
    /// does, and not at all on a prompt where CUDA does not.
    fn greedy_within_noise_floor(ocelotl: Option<usize>, cuda: Option<usize>) -> bool {
        match (ocelotl, cuda) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(o), Some(c)) => o >= c,
        }
    }

    /// How far ocelotl's own pick is ahead of the reference token at one
    /// position: the log-probability gap (equal to the logit gap), the
    /// reference token's 1-based rank (ties with it do not count against it)
    /// and its log-probability.
    #[derive(Debug)]
    struct DisagreementDetail {
        ocelotl_token: u32,
        gap_nats: f32,
        reference_rank: usize,
        reference_logprob: f32,
    }

    fn disagreement_detail(row: &[f32], reference: u32) -> DisagreementDetail {
        let ocelotl_token = argmax_first(row);
        let top = row[ocelotl_token as usize];
        let reference_logit = row[reference as usize];
        let log_sum_exp = row.iter().map(|v| (v - top).exp()).sum::<f32>().ln() + top;
        DisagreementDetail {
            ocelotl_token,
            gap_nats: top - reference_logit,
            reference_rank: 1 + row.iter().filter(|&&v| v > reference_logit).count(),
            reference_logprob: reference_logit - log_sum_exp,
        }
    }

    /// Ids of the `n` largest entries, largest first; ties keep the lower id.
    fn top_ids(row: &[f32], n: usize) -> Vec<u32> {
        let mut ids: Vec<u32> = (0..row.len() as u32).collect();
        ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
        ids.truncate(n);
        ids
    }

    /// Log-probability of any id under a softmax of `row`.
    fn log_softmax_lookup(row: &[f32]) -> impl Fn(u32) -> f32 + '_ {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum_exp = row.iter().map(|v| (v - top).exp()).sum::<f32>().ln() + top;
        move |id| row[id as usize] - log_sum_exp
    }

    #[test]
    fn top_ids_and_log_softmax_lookup_agree_with_hand_values() {
        let row = [1.0_f32, 3.0, 2.5, 0.0, 2.5];
        assert_eq!(top_ids(&row, 3), vec![1, 2, 4]);
        let lp = log_softmax_lookup(&row);
        let total: f32 = (0..5).map(|i| lp(i).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6);
        assert!((lp(1) - lp(3) - 3.0).abs() < 1e-6);
    }

    fn argmax_first(row: &[f32]) -> u32 {
        let mut best = 0;
        for (i, &v) in row.iter().enumerate().skip(1) {
            if v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    #[test]
    fn greedy_divergence_and_gate_follow_the_contract() {
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_divergence(&[1, 9, 3], &[1, 2, 3]), Some(1));
        assert_eq!(first_divergence(&[1, 2], &[1, 2, 3]), Some(2));
        assert!(greedy_within_noise_floor(None, None));
        assert!(greedy_within_noise_floor(None, Some(4)));
        assert!(greedy_within_noise_floor(Some(4), Some(4)));
        assert!(greedy_within_noise_floor(Some(9), Some(4)));
        assert!(!greedy_within_noise_floor(Some(3), Some(4)));
        assert!(!greedy_within_noise_floor(Some(90), None));
        assert_eq!(argmax_first(&[0.0, 2.0, 2.0, 1.0]), 1);
    }

    #[test]
    fn disagreement_detail_reports_gap_and_rank_of_the_reference_token() {
        // log-softmax differences equal logit differences.
        let row = [1.0_f32, 3.0, 2.5, 0.0, 2.5];
        let d = disagreement_detail(&row, 2);
        assert_eq!(d.ocelotl_token, 1);
        assert!((d.gap_nats - 0.5).abs() < 1e-6, "gap {}", d.gap_nats);
        assert_eq!(d.reference_rank, 2, "ties do not push the reference down");
        let lse = row.iter().map(|v| (v - 3.0).exp()).sum::<f32>().ln() + 3.0;
        assert!((d.reference_logprob - (2.5 - lse)).abs() < 1e-6);
        assert_eq!(disagreement_detail(&row, 3).reference_rank, 5);
        assert_eq!(disagreement_detail(&row, 1).gap_nats, 0.0);
    }

    #[derive(Debug, Deserialize)]
    struct GreedyReferenceFixture {
        n_predict: usize,
        prompts: Vec<GreedyReferencePrompt>,
    }

    #[derive(Debug, Deserialize)]
    struct GreedyReferencePrompt {
        prompt: usize,
        prompt_tokens: Vec<u32>,
        tokens: Vec<u32>,
        cuda_first_divergence: Option<usize>,
    }

    #[test]
    fn greedy_reference_fixture_matches_its_prompts() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("gemma4");
        let fixture: GreedyReferenceFixture =
            serde_json::from_str(&fs::read_to_string(root.join("greedy_cpu_q4_k_m.json")).unwrap())
                .unwrap();
        let prompts: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(root.join("greedy_prompts.json")).unwrap())
                .unwrap();
        assert_eq!(
            fixture.n_predict,
            prompts["n_predict"].as_u64().unwrap() as usize
        );
        assert_eq!(
            fixture.prompts.len(),
            prompts["prompts"].as_array().unwrap().len()
        );
        for (i, p) in fixture.prompts.iter().enumerate() {
            assert_eq!(p.prompt, i);
            assert_eq!(p.prompt_tokens[0], 2, "prompt {i} starts with BOS");
            assert!(!p.tokens.is_empty() && p.tokens.len() <= fixture.n_predict);
        }
    }

    /// Greedy generation, teacher-forced: one prefill over the prompt and
    /// llama.cpp CPU's completion gives ocelotl's argmax after each of
    /// llama.cpp's prefixes. Up to the first divergence that is exactly
    /// ocelotl's own greedy stream, so the first divergence is the same.
    ///
    /// A report, not a gate. The reference was generated by incremental
    /// decode while ocelotl prefills, and "no earlier than CUDA" rests on four
    /// CUDA divergences (`docs/validation/parity.md`). It records where each
    /// prompt first diverges and by how much; the KLD gate decides.
    #[test]
    #[ignore = "requires Gemma4 Q4_K_M GGUF; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_greedy_divergence_report() {
        let model_path = local_gemma4_gguf_path();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("gemma4");
        let fixture: GreedyReferenceFixture =
            serde_json::from_str(&fs::read_to_string(root.join("greedy_cpu_q4_k_m.json")).unwrap())
                .unwrap();
        let prompts: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(root.join("greedy_prompts.json")).unwrap())
                .unwrap();
        // Prompt ids: llama.cpp's by default, so the verdict measures the model
        // alone. OCELOTL_GEMMA4_GREEDY_PROMPT_IDS=ocelotl uses ocelotl's own
        // tokenizer instead, for an end-to-end run.
        let own_tokenizer = match std::env::var("OCELOTL_GEMMA4_GREEDY_PROMPT_IDS").as_deref() {
            Ok("ocelotl") => {
                Some(load_gemma4_gguf_tokenizer(&model_path).expect("tokenizer must build"))
            }
            Ok("llama") | Err(_) => None,
            Ok(other) => {
                panic!("OCELOTL_GEMMA4_GREEDY_PROMPT_IDS must be llama or ocelotl, got {other}")
            }
        };
        let (config, model) = load_text_projected_gemma4_model_with_native_attention(&model_path);
        let vocab = config.tokenizer_token_count;

        let mut rows = Vec::new();
        for p in &fixture.prompts {
            let prompt_tokens: Vec<u32> = match &own_tokenizer {
                Some(tokenizer) => tokenizer
                    .encode_with_configured_bos(prompts["prompts"][p.prompt].as_str().unwrap())
                    .expect("prompt must encode")
                    .iter()
                    .map(|t| t.0)
                    .collect(),
                None => p.prompt_tokens.clone(),
            };
            let mut sequence: Vec<TokenId> = prompt_tokens.iter().map(|&t| TokenId(t)).collect();
            sequence.extend(p.tokens[..p.tokens.len() - 1].iter().map(|&t| TokenId(t)));
            let logits = model
                .prefill_logits_from(&sequence, prompt_tokens.len() - 1)
                .expect("teacher-forced prefill must run");
            let argmax: Vec<u32> = logits.chunks_exact(vocab).map(argmax_first).collect();
            assert_eq!(argmax.len(), p.tokens.len());
            let ocelotl = first_divergence(&argmax, &p.tokens);
            let ok = greedy_within_noise_floor(ocelotl, p.cuda_first_divergence);
            if let Ok(path) = std::env::var("OCELOTL_GEMMA4_GREEDY_TOPK_DIR") {
                // Diagnostic: ocelotl's top-40 log-probabilities at every
                // position, plus the stop token and the two newline tokens,
                // to compare per token against llama.cpp's own top-40.
                let positions: Vec<serde_json::Value> = logits
                    .chunks_exact(vocab)
                    .enumerate()
                    .map(|(position, row)| {
                        let lp = log_softmax_lookup(row);
                        let entry = |id: u32| serde_json::json!({"id": id, "logprob": lp(id)});
                        let top: Vec<serde_json::Value> =
                            top_ids(row, 40).into_iter().map(entry).collect();
                        let probe: Vec<serde_json::Value> =
                            [106_u32, 107, 108].into_iter().map(entry).collect();
                        serde_json::json!({ "position": position, "top": top, "probe": probe })
                    })
                    .collect();
                fs::create_dir_all(&path).expect("top-k dir must create");
                fs::write(
                    Path::new(&path).join(format!("prompt-{}.json", p.prompt)),
                    serde_json::to_string(&positions).unwrap(),
                )
                .expect("top-k dump must write");
            }
            // Every teacher-forced position where ocelotl's pick differs from
            // llama.cpp CPU's token, with how far apart the two are. Positions
            // after the first are on llama.cpp's context, not ocelotl's own.
            let disagreements: Vec<serde_json::Value> = logits
                .chunks_exact(vocab)
                .zip(&p.tokens)
                .enumerate()
                .filter(|(_, (row, reference))| argmax_first(row) != **reference)
                .map(|(position, (row, &reference))| {
                    let d = disagreement_detail(row, reference);
                    serde_json::json!({
                        "position": position,
                        "llama_cpp_token": reference,
                        "ocelotl_token": d.ocelotl_token,
                        "gap_nats": d.gap_nats,
                        "llama_cpp_token_rank": d.reference_rank,
                        "llama_cpp_token_logprob": d.reference_logprob,
                    })
                })
                .collect();
            rows.push(serde_json::json!({
                "disagreements": disagreements,
                "prompt": p.prompt,
                "prompt_ids": if own_tokenizer.is_some() { "ocelotl" } else { "llama.cpp" },
                "prompt_ids_match_llama_cpp": prompt_tokens == p.prompt_tokens,
                "tokens": p.tokens.len(),
                "ocelotl_first_divergence": ocelotl,
                "cuda_first_divergence": p.cuda_first_divergence,
                "no_earlier_than_cuda": ok,
            }));
        }
        let report = serde_json::to_string_pretty(&rows).unwrap();
        eprintln!("{report}");
        if let Ok(path) = std::env::var("OCELOTL_GEMMA4_GREEDY_REPORT") {
            fs::write(&path, &report).expect("greedy report must write");
        }
    }

    /// Smoke test, free-running: does ocelotl's own greedy output read
    /// sensibly? Prompt 0 is "The capital of France is", on llama.cpp's prompt
    /// ids. Each step re-runs a full prefill, as ocelotl's Gemma4 decode does.
    /// Checked by token id (9079 " Paris", 236761 ".") so the tokenizer, which
    /// is still under repair, is not part of the check.
    #[test]
    #[ignore = "requires Gemma4 Q4_K_M GGUF; see docs/artifact-preparation.md"]
    fn local_gemma4_q4_k_m_greedy_smoke_answers_paris() {
        let model_path = local_gemma4_gguf_path();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("gemma4");
        let fixture: GreedyReferenceFixture =
            serde_json::from_str(&fs::read_to_string(root.join("greedy_cpu_q4_k_m.json")).unwrap())
                .unwrap();
        let (_, model) = load_text_projected_gemma4_model_with_native_attention(&model_path);
        // llama.cpp's prompt ids by default; OCELOTL_GEMMA4_GREEDY_PROMPT_IDS=
        // ocelotl tokenizes the prompt with ocelotl's own tokenizer, end to end.
        let mut sequence: Vec<TokenId> =
            match std::env::var("OCELOTL_GEMMA4_GREEDY_PROMPT_IDS").as_deref() {
                Ok("ocelotl") => {
                    let prompts: serde_json::Value = serde_json::from_str(
                        &fs::read_to_string(root.join("greedy_prompts.json")).unwrap(),
                    )
                    .unwrap();
                    let ids = load_gemma4_gguf_tokenizer(&model_path)
                        .expect("tokenizer must build")
                        .encode_with_configured_bos(prompts["prompts"][0].as_str().unwrap())
                        .expect("prompt must encode");
                    eprintln!("prompt 0 ids from ocelotl's tokenizer: {ids:?}");
                    ids
                }
                _ => fixture.prompts[0]
                    .prompt_tokens
                    .iter()
                    .map(|&t| TokenId(t))
                    .collect(),
            };
        let mut generated = Vec::new();
        for _ in 0..2 {
            let logits = model.prefill(&sequence).expect("prefill must run");
            let next = argmax_first(&logits);
            generated.push(next);
            sequence.push(TokenId(next));
        }
        eprintln!("prompt 0 continues with token ids {generated:?}");
        assert_eq!(generated, vec![9079, 236761], "expected \" Paris.\"");
    }

    fn load_text_projected_gemma4_model_with_native_attention(
        model_path: &Path,
    ) -> (Gemma4Config, Gemma4TextModel) {
        let manifest = inspect_gguf(model_path).expect("local Gemma4 GGUF must inspect");
        let mut config =
            Gemma4Config::try_from(&manifest).expect("local Gemma4 GGUF config must parse");
        assert!(
            config.multimodal,
            "selected real Gemma4 artifact should still be recorded as multimodal"
        );
        config.multimodal = false;
        let started = std::time::Instant::now();
        let model =
            load_gemma4_text_model_from_gguf(model_path, config.clone(), local_cpu_backend())
                .expect("Gemma4 text model must load from GGUF");
        eprintln!("model loaded in {:.1}s", started.elapsed().as_secs_f64());
        (config, model)
    }

    #[test]
    fn regression_lock_fixtures_are_well_formed() {
        for quant in GateQuant::ALL {
            regression_lock_fixture_is_well_formed(quant);
        }
    }

    fn regression_lock_fixture_is_well_formed(quant: GateQuant) {
        let lock = load_gate_fixture("regression_lock", quant);
        let tokens = lock["tokens"].as_array().expect("tokens");
        let first = lock["first_scored_position"].as_u64().unwrap() as usize;
        assert_eq!(tokens.len(), 1024, "one n_ctx chunk");
        assert_eq!(
            first,
            tokens.len() / 2,
            "llama-perplexity's first scored position"
        );
        assert_eq!(tokens[0], 2, "chunk 1 starts with BOS");
        let fingerprint = lock["logits_fnv1a64"].as_str().unwrap();
        assert_eq!(fingerprint.len(), 16);
        assert!(u64::from_str_radix(fingerprint, 16).is_ok());
        let pin: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("fixtures")
                    .join("gemma4")
                    .join("llama_cpp_reference.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let artifact = &pin["artifacts"][lock["artifact"].as_str().unwrap()];
        assert_eq!(lock["artifact_sha256"], artifact["sha256"]);
        assert_eq!(lock["artifact_bytes"], artifact["bytes"]);
    }

    /// Regression lock (option C): chunk 1 of the KLD corpus through the CPU
    /// path must give exactly the pinned logits fingerprint. Run by
    /// `tools/verify.ps1 -Mode Full` when the model file is present, after
    /// it checks the file's SHA-256; this test checks its byte length.
    #[test]
    #[ignore = "requires a pinned Gemma4 GGUF; run by tools/verify.ps1 -Mode Full"]
    fn local_gemma4_chunk1_logits_match_the_regression_lock() {
        if !cfg!(all(windows, target_env = "msvc")) {
            // The locks pin bits that depend on the Windows UCRT's cosf, sinf
            // and powf (RopeArithmetic::GgmlX86; docs/validation/parity.md).
            // Another target's libm may round differently, giving other, not
            // wrong, bits, so the lock cannot judge it.
            eprintln!(
                "SKIPPED: the Gemma4 regression locks are recorded on x86_64-pc-windows-msvc and cannot judge this target"
            );
            return;
        }
        let model_path = local_gemma4_gguf_path();
        let quant = GateQuant::of_model(&model_path);
        let lock = load_gate_fixture("regression_lock", quant);
        let bytes = fs::metadata(&model_path)
            .unwrap_or_else(|err| panic!("{}: {err}", model_path.display()))
            .len();
        assert_eq!(
            bytes,
            lock["artifact_bytes"].as_u64().unwrap(),
            "{} is not the pinned {}",
            model_path.display(),
            lock["artifact"]
        );
        if std::env::var("OCELOTL_GEMMA4_THREADS").is_err() {
            // SAFETY: set before any thread of this test reads the variable.
            unsafe { std::env::set_var("OCELOTL_GEMMA4_THREADS", "16") };
        }
        let (_, model) = load_text_projected_gemma4_model_with_native_attention(&model_path);
        let tokens: Vec<TokenId> = lock["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| TokenId(t.as_u64().unwrap() as u32))
            .collect();
        let first = lock["first_scored_position"].as_u64().unwrap() as usize;
        let started = std::time::Instant::now();
        let logits = model
            .prefill_logits_from(&tokens, first)
            .expect("chunk-1 prefill must run");
        let got = format!("{:016x}", logits_fingerprint(&logits));
        let want = lock["logits_fnv1a64"].as_str().unwrap();
        eprintln!(
            "regression lock: chunk-1 logits fnv1a64 {got} (pinned {want}) in {:.1}s",
            started.elapsed().as_secs_f64()
        );
        assert_eq!(
            got,
            want,
            "chunk-1 logits of {} changed. If the change is intended, update \
             fixtures/gemma4/regression_lock_{}.json in the same PR and re-run the full \
             noise-floor gate (docs/validation/parity.md)",
            quant.artifact(),
            quant.label()
        );
    }

    /// The CPU backend for the opt-in harnesses: serial by default, or the
    /// scalar kernels on `OCELOTL_GEMMA4_THREADS` threads. Threads split
    /// outputs only, so the logits are bit-identical either way.
    fn local_cpu_backend() -> ocelotl_kernels::SharedKernelBackend {
        match std::env::var("OCELOTL_GEMMA4_THREADS") {
            Ok(v) => {
                let threads: usize = v.parse().expect("OCELOTL_GEMMA4_THREADS must be a count");
                eprintln!("CPU backend: scalar kernels on {threads} threads");
                std::sync::Arc::new(
                    ocelotl_kernels::CpuKernelBackend::with_mode_and_threads(
                        ocelotl_kernels::CpuKernelMode::Scalar,
                        threads,
                    )
                    .expect("threaded CPU backend must build"),
                )
            }
            Err(_) => ocelotl_kernels::default_kernel_backend(),
        }
    }

    /// FNV-1a 64 over the logits' bit patterns: equal fingerprints across two
    /// runs mean bit-identical logits (barring a 64-bit collision), and any
    /// single changed bit changes it.
    fn logits_fingerprint(logits: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for value in logits {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    #[test]
    fn logits_fingerprint_is_fnv1a_and_sees_one_ulp() {
        // FNV-1a 64 of the empty input is the offset basis.
        assert_eq!(logits_fingerprint(&[]), 0xcbf2_9ce4_8422_2325);
        // FNV-1a 64 of the four bytes 00 00 80 3f (1.0f32, little-endian).
        let mut want = 0xcbf2_9ce4_8422_2325_u64;
        for byte in [0x00_u8, 0x00, 0x80, 0x3f] {
            want = (want ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_eq!(logits_fingerprint(&[1.0]), want);
        let one_ulp_up = f32::from_bits(1.0_f32.to_bits() + 1);
        assert_ne!(
            logits_fingerprint(&[1.0, 2.0]),
            logits_fingerprint(&[one_ulp_up, 2.0])
        );
    }

    fn local_gemma4_gguf_path() -> PathBuf {
        if let Ok(path) = std::env::var("OCELOTL_GEMMA4_GGUF_PATH") {
            return PathBuf::from(path);
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("local-artifacts")
            .join("gemma4_e4b_it_q4_k_m")
            .join("google_gemma-4-E4B-it-Q4_K_M.gguf")
    }

    fn local_llama_tokenize_path() -> PathBuf {
        if let Ok(path) = std::env::var("OCELOTL_LLAMA_TOKENIZE_PATH") {
            return PathBuf::from(path);
        }
        let executable = if cfg!(windows) {
            "llama-tokenize.exe"
        } else {
            "llama-tokenize"
        };
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("local-artifacts")
            .join("llama_cpp")
            .join(executable)
    }

    fn local_llama_debug_path() -> PathBuf {
        if let Ok(path) = std::env::var("OCELOTL_LLAMA_DEBUG_PATH") {
            return PathBuf::from(path);
        }
        let executable = if cfg!(windows) {
            "llama-debug.exe"
        } else {
            "llama-debug"
        };
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("local-artifacts")
            .join("llama_cpp")
            .join(executable)
    }

    fn run_llama_tokenize_ids(
        llama_tokenize: &Path,
        model_path: &Path,
        input: &str,
        add_bos: bool,
    ) -> Vec<u32> {
        let mut command = Command::new(llama_tokenize);
        command
            .arg("--model")
            .arg(model_path)
            .arg("--prompt")
            .arg(input)
            .arg("--ids")
            .arg("--no-escape")
            .arg("--log-disable");
        if !add_bos {
            command.arg("--no-bos");
        }

        let output = command.output().unwrap_or_else(|err| {
            panic!(
                "failed to run llama-tokenize at {}: {err}",
                llama_tokenize.display()
            )
        });
        assert!(
            output.status.success(),
            "llama-tokenize failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        parse_llama_tokenize_ids(&output.stdout).unwrap_or_else(|err| {
            panic!(
                "failed to parse llama-tokenize stdout: {err}\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        })
    }

    fn parse_llama_tokenize_ids(stdout: &[u8]) -> std::result::Result<Vec<u32>, String> {
        let rendered = std::str::from_utf8(stdout)
            .map_err(|err| format!("llama-tokenize stdout was not UTF-8: {err}"))?;
        let start = rendered
            .find('[')
            .ok_or_else(|| format!("missing '[' in llama-tokenize stdout: {rendered:?}"))?;
        let tail = &rendered[start + 1..];
        let end = tail
            .find(']')
            .ok_or_else(|| format!("missing ']' in llama-tokenize stdout: {rendered:?}"))?;
        let ids = tail[..end].trim();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        ids.split(',')
            .map(|part| {
                let trimmed = part.trim();
                trimmed
                    .parse::<u32>()
                    .map_err(|err| format!("invalid llama-tokenize token id {trimmed:?}: {err}"))
            })
            .collect()
    }

    fn unique_llama_debug_output_dir() -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after Unix epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "ocelotl-gemma4-llama-debug-{}-{nanos}",
            std::process::id()
        ))
    }

    fn run_llama_debug_logits(
        llama_debug: &Path,
        model_path: &Path,
        input: &str,
        output_dir: &Path,
    ) -> Vec<f32> {
        fs::create_dir_all(output_dir).unwrap_or_else(|err| {
            panic!(
                "failed to create llama-debug output dir {}: {err}",
                output_dir.display()
            )
        });

        let output = Command::new(llama_debug)
            .arg("--model")
            .arg(model_path)
            .arg("--prompt")
            .arg(input)
            .arg("--no-escape")
            .arg("--flash-attn")
            .arg("off")
            .arg("--cache-type-k")
            .arg("f32")
            .arg("--cache-type-v")
            .arg("f32")
            .arg("--no-repack")
            .arg("--save-logits")
            .arg("--logits-output-dir")
            .arg(output_dir)
            .output()
            .unwrap_or_else(|err| {
                panic!(
                    "failed to run llama-debug at {}: {err}",
                    llama_debug.display()
                )
            });
        assert!(
            output.status.success(),
            "llama-debug failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let logits_path = llama_debug_logits_text_path(output_dir);
        let raw = fs::read_to_string(&logits_path).unwrap_or_else(|err| {
            panic!(
                "failed to read llama-debug logits text at {}: {err}",
                logits_path.display()
            )
        });
        parse_llama_debug_logits_text(&raw).unwrap_or_else(|err| {
            panic!(
                "failed to parse llama-debug logits text at {}: {err}",
                logits_path.display()
            )
        })
    }

    fn run_llama_debug_tensor_summaries(
        llama_debug: &Path,
        model_path: &Path,
        input: &str,
        tensor_names: &[&str],
    ) -> BTreeMap<String, LlamaDebugTensorSummary> {
        let mut command = Command::new(llama_debug);
        command
            .arg("--model")
            .arg(model_path)
            .arg("--prompt")
            .arg(input)
            .arg("--no-escape")
            .arg("--flash-attn")
            .arg("off")
            .arg("--cache-type-k")
            .arg("f32")
            .arg("--cache-type-v")
            .arg("f32")
            .arg("--no-repack")
            .arg("--no-warmup")
            .arg("--verbose");
        if !tensor_names.is_empty() {
            command
                .arg("--tensor-filter")
                .arg(format!("({})$", tensor_names.join("|")));
        }

        let output = command.output().unwrap_or_else(|err| {
            panic!(
                "failed to run llama-debug at {}: {err}",
                llama_debug.display()
            )
        });
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "llama-debug tensor run failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            stdout,
            stderr
        );

        let raw = format!("{stdout}\n{stderr}");
        parse_llama_debug_tensor_summaries(&raw, tensor_names).unwrap_or_else(|err| {
            panic!(
                "failed to parse llama-debug tensor summaries: {err}\nstdout:\n{}\nstderr:\n{}",
                stdout, stderr
            )
        })
    }

    fn llama_debug_logits_text_path(output_dir: &Path) -> PathBuf {
        let mut candidates = Vec::new();
        for entry in fs::read_dir(output_dir).unwrap_or_else(|err| {
            panic!(
                "failed to read llama-debug output dir {}: {err}",
                output_dir.display()
            )
        }) {
            let path = entry
                .unwrap_or_else(|err| panic!("failed to read llama-debug output entry: {err}"))
                .path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("txt") {
                continue;
            }
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if name.ends_with("-prompt.txt") {
                continue;
            }
            candidates.push(path);
        }

        assert_eq!(
            candidates.len(),
            1,
            "expected exactly one llama-debug logits .txt file in {}, got {:?}",
            output_dir.display(),
            candidates
        );
        candidates.remove(0)
    }

    fn parse_llama_debug_selected_logits_text(
        raw: &str,
        selected_token_ids: &[u32],
    ) -> std::result::Result<BTreeMap<u32, f32>, String> {
        let mut selected = BTreeMap::new();
        for token_id in selected_token_ids {
            if selected.insert(*token_id, None).is_some() {
                return Err(format!("duplicate selected logit token id {token_id}"));
            }
        }

        for (line_idx, line) in raw.lines().enumerate() {
            let Some((left, right)) = line.split_once(':') else {
                continue;
            };
            let token_id = left.trim().parse::<u32>().map_err(|err| {
                format!(
                    "invalid llama-debug logit token id {:?} on line {}: {err}",
                    left.trim(),
                    line_idx + 1
                )
            })?;
            let Some(slot) = selected.get_mut(&token_id) else {
                continue;
            };
            let value = right.trim().parse::<f32>().map_err(|err| {
                format!(
                    "invalid llama-debug logit value {:?} for token id {} on line {}: {err}",
                    right.trim(),
                    token_id,
                    line_idx + 1
                )
            })?;
            if !value.is_finite() {
                return Err(format!(
                    "non-finite llama-debug logit value {value} for token id {token_id}"
                ));
            }
            *slot = Some(value);
        }

        let mut parsed = BTreeMap::new();
        for (token_id, value) in selected {
            let value =
                value.ok_or_else(|| format!("missing selected logit token id {token_id}"))?;
            parsed.insert(token_id, value);
        }
        Ok(parsed)
    }

    fn parse_llama_debug_logits_text(raw: &str) -> std::result::Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for (line_idx, line) in raw.lines().enumerate() {
            let Some((left, right)) = line.split_once(':') else {
                continue;
            };
            let token_id = left.trim().parse::<usize>().map_err(|err| {
                format!(
                    "invalid llama-debug logit token id {:?} on line {}: {err}",
                    left.trim(),
                    line_idx + 1
                )
            })?;
            if token_id != logits.len() {
                return Err(format!(
                    "expected token id {}, got {token_id} on line {}",
                    logits.len(),
                    line_idx + 1
                ));
            }
            let value = right.trim().parse::<f32>().map_err(|err| {
                format!(
                    "invalid llama-debug logit value {:?} for token id {} on line {}: {err}",
                    right.trim(),
                    token_id,
                    line_idx + 1
                )
            })?;
            if !value.is_finite() {
                return Err(format!(
                    "non-finite llama-debug logit value {value} for token id {token_id}"
                ));
            }
            logits.push(value);
        }
        if logits.is_empty() {
            return Err("llama-debug logits text did not contain any `id: value` rows".to_string());
        }
        Ok(logits)
    }

    fn parse_llama_debug_tensor_summaries(
        raw: &str,
        tensor_names: &[&str],
    ) -> std::result::Result<BTreeMap<String, LlamaDebugTensorSummary>, String> {
        let expected: BTreeSet<&str> = tensor_names.iter().copied().collect();
        if expected.len() != tensor_names.len() {
            return Err("duplicate llama-debug tensor names requested".to_string());
        }

        let mut summaries = BTreeMap::new();
        let mut pending: Option<(String, Vec<usize>, Vec<Vec<f32>>)> = None;

        for line in raw.lines() {
            if let Some((name, shape)) = parse_llama_debug_tensor_header(line, &expected)? {
                if pending.is_some() {
                    let pending_name = pending.as_ref().map(|(name, _, _)| name.as_str()).unwrap();
                    return Err(format!(
                        "missing sum line for llama-debug tensor {pending_name}"
                    ));
                }
                pending = Some((name, shape, Vec::new()));
                continue;
            }

            let trimmed = line.trim();
            if let Some(sum_text) = trimmed.strip_prefix("sum =") {
                let Some((name, shape, edge_samples)) = pending.take() else {
                    continue;
                };
                let sum = sum_text.trim().parse::<f32>().map_err(|err| {
                    format!(
                        "invalid llama-debug tensor sum {:?} for {name}: {err}",
                        sum_text.trim()
                    )
                })?;
                if !sum.is_finite() {
                    return Err(format!(
                        "non-finite llama-debug tensor sum {sum} for {name}"
                    ));
                }
                summaries.insert(
                    name,
                    LlamaDebugTensorSummary {
                        shape,
                        sum,
                        edge_samples,
                    },
                );
                continue;
            }

            if let Some((name, _, edge_samples)) = pending.as_mut() {
                if let Some(sample_row) = parse_llama_debug_tensor_edge_row(line, name)? {
                    edge_samples.push(sample_row);
                }
            }
        }

        if let Some((name, _, _)) = pending {
            return Err(format!("missing sum line for llama-debug tensor {name}"));
        }

        for tensor_name in tensor_names {
            if !summaries.contains_key(*tensor_name) {
                return Err(format!(
                    "missing llama-debug tensor summary for {tensor_name}"
                ));
            }
        }

        Ok(summaries)
    }

    fn parse_llama_debug_tensor_edge_row(
        line: &str,
        tensor_name: &str,
    ) -> std::result::Result<Option<Vec<f32>>, String> {
        let trimmed = line.trim();
        if !trimmed.starts_with('[') || !trimmed.contains(',') {
            return Ok(None);
        }

        let mut values = Vec::new();
        for part in trimmed.split(',') {
            let value = part.trim().trim_matches(['[', ']', ' ']);
            if value.is_empty() || value == "..." {
                continue;
            }
            let parsed = value.parse::<f32>().map_err(|err| {
                format!("invalid llama-debug tensor edge sample {value:?} for {tensor_name}: {err}")
            })?;
            if !parsed.is_finite() {
                return Err(format!(
                    "non-finite llama-debug tensor edge sample {parsed} for {tensor_name}"
                ));
            }
            values.push(parsed);
        }

        Ok((!values.is_empty()).then_some(values))
    }

    fn parse_llama_debug_tensor_header(
        line: &str,
        expected: &BTreeSet<&str>,
    ) -> std::result::Result<Option<(String, Vec<usize>)>, String> {
        let Some((_, right)) = line.split_once("common_debug_cb_eval:") else {
            return Ok(None);
        };
        let Some(name) = right.split_whitespace().next() else {
            return Ok(None);
        };
        if !expected.contains(name) {
            return Ok(None);
        }
        let Some(shape_start) = line.rfind("= {") else {
            return Err(format!(
                "missing trailing shape for llama-debug tensor {name}: {line:?}"
            ));
        };
        let shape_text = &line[shape_start + 3..];
        let Some(shape_end) = shape_text.find('}') else {
            return Err(format!(
                "unterminated trailing shape for llama-debug tensor {name}: {line:?}"
            ));
        };
        let dims = shape_text[..shape_end]
            .split(',')
            .map(|part| {
                let trimmed = part.trim();
                trimmed.parse::<usize>().map_err(|err| {
                    format!("invalid llama-debug tensor dimension {trimmed:?} for {name}: {err}")
                })
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if dims.is_empty() {
            return Err(format!("empty llama-debug tensor shape for {name}"));
        }

        Ok(Some((name.to_string(), dims)))
    }

    fn shape_element_count(shape: &[usize]) -> Option<usize> {
        shape
            .iter()
            .try_fold(1_usize, |acc, dim| acc.checked_mul(*dim))
    }

    fn assert_llama_debug_edge_samples_close(
        name: &str,
        llama_shape: &[usize],
        llama_samples: &[Vec<f32>],
        ocelotl_values: &[f32],
        tolerance: f32,
    ) {
        assert_eq!(
            llama_shape.len(),
            4,
            "llama-debug tensor {name} must expose a four-dimensional shape"
        );
        assert_eq!(
            &llama_shape[2..],
            &[1, 1],
            "selected-element comparison for {name} expects singleton outer dimensions"
        );
        let width = llama_shape[0];
        let rows = llama_shape[1];
        assert_eq!(
            ocelotl_values.len(),
            width * rows,
            "Ocelotl tensor {name} length must match llama-debug shape"
        );
        assert_eq!(
            llama_samples.len(),
            rows,
            "llama-debug tensor {name} must provide one edge-sample row per token"
        );

        let sample_indices = if width > 6 {
            vec![0, 1, 2, width - 3, width - 2, width - 1]
        } else {
            (0..width).collect()
        };
        for (row, samples) in llama_samples.iter().enumerate() {
            assert_eq!(
                samples.len(),
                sample_indices.len(),
                "llama-debug tensor {name} row {row} edge-sample count changed"
            );
            for (&column, &want) in sample_indices.iter().zip(samples) {
                let got = ocelotl_values[row * width + column];
                let diff = (got - want).abs();
                assert!(
                    diff <= tolerance,
                    "Gemma4 tensor {name}[row={row}, column={column}]: got {got}, llama.cpp {want}, diff {diff} exceeds tolerance {tolerance}"
                );
            }
        }
    }

    fn ocelotl_slice_for_llama_shape<'a>(
        name: &str,
        llama_shape: &[usize],
        values: &'a [f32],
        final_token_width: usize,
    ) -> &'a [f32] {
        let element_count = shape_element_count(llama_shape).unwrap_or_else(|| {
            panic!("llama-debug tensor {name} shape {llama_shape:?} element count must fit usize")
        });
        if element_count == values.len() {
            return values;
        }
        if element_count == final_token_width {
            let start = values.len() - final_token_width;
            return &values[start..start + final_token_width];
        }
        panic!(
            "llama-debug tensor {name} shape {llama_shape:?} has {element_count} elements, expected either Ocelotl full length {} or final-token length {final_token_width}",
            values.len()
        );
    }

    fn sum_f32(values: &[f32]) -> f32 {
        values.iter().copied().sum()
    }

    fn assert_sum_close(name: &str, got: f32, want: f32, tolerance: f32) {
        let diff = (got - want).abs();
        assert!(
            diff <= tolerance,
            "Gemma4 tensor {name} sum: got {got}, llama.cpp {want}, diff {diff} exceeds tolerance {tolerance}"
        );
    }
}
