use std::collections::HashSet;

use ocelotl_core::{OcelotlError, Result, TokenId, TokenizerError};
use tokenizers::{
    AddedToken, SplitDelimiterBehavior,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

use crate::{Tokenizer, spm_bpe::SpmBpe};

/// How a GGUF tokenizer splits text before BPE, chosen from
/// `tokenizer.ggml.model` and `tokenizer.ggml.pre` the way llama.cpp chooses
/// (`src/llama-vocab.cpp` at the pinned tag). An unknown pair is an error:
/// there is no fallback to another scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufPreTokenizer {
    /// GPT-2 byte-level BPE with the GPT-2 split (`model = "gpt2"`,
    /// `pre = "gpt2"`).
    Gpt2,
    /// GPT-2 byte-level BPE with Qwen2's split: digits one at a time, among
    /// other differences (`model = "gpt2"`, `pre = "qwen2"`).
    Qwen2,
    /// Qwen2's split with combining marks counted as letters (`model = "gpt2"`,
    /// `pre = "qwen35"`): Qwen3.5 and later.
    Qwen35,
    /// SentencePiece-style BPE over raw UTF-8 with `▁` for spaces
    /// (`model = "gemma4"`; llama.cpp sets `pre = "gemma4"` itself).
    SentencePieceBpe,
}

/// Qwen2's split, as llama.cpp writes it for `LLAMA_VOCAB_PRE_TYPE_QWEN2`.
const QWEN2_SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5's, as llama.cpp writes it for `LLAMA_VOCAB_PRE_TYPE_QWEN35`.
const QWEN35_SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl GgufPreTokenizer {
    pub fn select(model: Option<&str>, pre: Option<&str>) -> Result<Self> {
        match (model, pre) {
            (Some("gemma4"), None | Some("gemma4")) => Ok(Self::SentencePieceBpe),
            (Some("gemma4"), Some(other)) => Err(tokenizer_error(format!(
                "tokenizer.ggml.pre = {other:?} conflicts with tokenizer.ggml.model = \"gemma4\", \
                 which implies pre = \"gemma4\""
            ))),
            (Some("gpt2"), Some("gpt2")) => Ok(Self::Gpt2),
            (Some("gpt2"), Some("qwen2")) => Ok(Self::Qwen2),
            (Some("gpt2"), Some("qwen35")) => Ok(Self::Qwen35),
            (Some("gpt2"), pre) => Err(tokenizer_error(format!(
                "unsupported GGUF pre-tokenizer {pre:?} for tokenizer.ggml.model = \"gpt2\"; \
                 supported: \"gpt2\", \"qwen2\", \"qwen35\""
            ))),
            (model, _) => Err(tokenizer_error(format!(
                "unsupported GGUF tokenizer.ggml.model {model:?}; supported: \"gemma4\", \"gpt2\""
            ))),
        }
    }
}

/// Special-token IDs carried by GGUF tokenizer metadata.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GgufSpecialTokens {
    pub bos_token_id: Option<TokenId>,
    pub eos_token_id: Option<TokenId>,
    pub unknown_token_id: Option<TokenId>,
    pub padding_token_id: Option<TokenId>,
    pub mask_token_id: Option<TokenId>,
}

/// GGUF/llama.cpp token type values from `tokenizer.ggml.token_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufTokenType {
    Undefined,
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl GgufTokenType {
    pub fn from_gguf_i32(raw: i32) -> Result<Self> {
        match raw {
            0 => Ok(Self::Undefined),
            1 => Ok(Self::Normal),
            2 => Ok(Self::Unknown),
            3 => Ok(Self::Control),
            4 => Ok(Self::UserDefined),
            5 => Ok(Self::Unused),
            6 => Ok(Self::Byte),
            _ => Err(tokenizer_error(format!(
                "unknown GGUF tokenizer token_type value {raw}"
            ))),
        }
    }
}

/// Tokenizer-owned projection of GGUF byte-level BPE metadata.
///
/// `ocelotl-loader` owns GGUF file parsing. This spec intentionally contains
/// only the in-memory parts needed to construct tokenizer behavior so the
/// tokenizer crate does not depend on loader-owned artifact types.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufBpeTokenizerSpec {
    pub model: Option<String>,
    pub pre: Option<String>,
    pub tokens: Vec<String>,
    pub token_types: Vec<GgufTokenType>,
    pub merges: Vec<String>,
    pub special_tokens: GgufSpecialTokens,
    pub add_bos_token: bool,
    pub add_space_prefix: bool,
    pub byte_fallback: bool,
}

impl GgufBpeTokenizerSpec {
    pub fn new(tokens: Vec<String>, merges: Vec<String>) -> Self {
        Self {
            model: None,
            pre: None,
            tokens,
            token_types: vec![],
            merges,
            special_tokens: GgufSpecialTokens::default(),
            add_bos_token: false,
            add_space_prefix: false,
            byte_fallback: false,
        }
    }
}

/// Concrete tokenizer backed by GGUF embedded byte-level BPE metadata.
pub struct GgufBpeTokenizer {
    inner: Inner,
    pre_tokenizer: GgufPreTokenizer,
    special_tokens: GgufSpecialTokens,
    add_bos_token: bool,
    add_space_prefix: bool,
}

impl std::fmt::Debug for GgufBpeTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufBpeTokenizer")
            .field("pre_tokenizer", &self.pre_tokenizer)
            .field("special_tokens", &self.special_tokens)
            .field("add_bos_token", &self.add_bos_token)
            .field("add_space_prefix", &self.add_space_prefix)
            .finish_non_exhaustive()
    }
}

impl GgufBpeTokenizer {
    pub fn from_spec(spec: GgufBpeTokenizerSpec) -> Result<Self> {
        validate_spec(&spec)?;

        let unknown_token = spec
            .special_tokens
            .unknown_token_id
            .map(|id| token_for_id(&spec.tokens, id, "unknown_token_id"))
            .transpose()?;
        let vocab = vocab_from_tokens(&spec.tokens)?;
        let merges = parse_merges(&spec.merges)?;
        let added =
            added_tokens_from_metadata(&spec.tokens, &spec.token_types, spec.special_tokens)?;
        let pre_tokenizer = GgufPreTokenizer::select(spec.model.as_deref(), spec.pre.as_deref())?;

        if pre_tokenizer == GgufPreTokenizer::SentencePieceBpe {
            let specials = added
                .ids
                .iter()
                .map(|&id| (spec.tokens[id as usize].clone(), id))
                .collect();
            let mut skip_on_decode = vec![false; spec.tokens.len()];
            for &id in &added.skip_on_decode {
                skip_on_decode[id as usize] = true;
            }
            // llama.cpp turns BOS on for this scheme even when the GGUF says
            // otherwise (ggml-org/llama.cpp PR 21500).
            return Ok(Self {
                inner: Inner::SentencePiece(Box::new(SpmBpe::new(
                    &spec.tokens,
                    &merges,
                    specials,
                    skip_on_decode,
                ))),
                pre_tokenizer,
                special_tokens: spec.special_tokens,
                add_bos_token: true,
                add_space_prefix: spec.add_space_prefix,
            });
        }

        let mut builder = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .byte_fallback(spec.byte_fallback);
        if let Some(unknown_token) = unknown_token {
            builder = builder.unk_token(unknown_token);
        }

        let model = builder.build().map_err(|source| {
            tokenizer_error_with_source("failed to build GGUF BPE tokenizer model", source)
        })?;
        let byte_level = ByteLevel::default().add_prefix_space(spec.add_space_prefix);
        let mut inner = tokenizers::Tokenizer::new(model);
        match pre_tokenizer {
            GgufPreTokenizer::Gpt2 => {
                inner.with_pre_tokenizer(Some(byte_level));
            }
            GgufPreTokenizer::Qwen2 | GgufPreTokenizer::Qwen35 => {
                let pattern = if pre_tokenizer == GgufPreTokenizer::Qwen2 {
                    QWEN2_SPLIT
                } else {
                    QWEN35_SPLIT
                };
                let split = Split::new(
                    SplitPattern::Regex(pattern.to_string()),
                    SplitDelimiterBehavior::Isolated,
                    false,
                )
                .map_err(|source| {
                    tokenizer_error_with_source("failed to build the Qwen split", source)
                })?;
                inner.with_pre_tokenizer(Some(Sequence::new(vec![
                    split.into(),
                    byte_level.use_regex(false).into(),
                ])));
            }
            GgufPreTokenizer::SentencePieceBpe => unreachable!("handled above"),
        }
        inner.with_post_processor(Some(ByteLevel::default()));
        inner.with_decoder(Some(ByteLevel::default()));

        if !added.normal_tokens.is_empty() {
            inner.add_tokens(added.normal_tokens).map_err(|source| {
                tokenizer_error_with_source("failed to register GGUF added tokens", source)
            })?;
        }
        let added_specials = added.special_tokens;
        if !added_specials.is_empty() {
            inner.add_special_tokens(added_specials).map_err(|source| {
                tokenizer_error_with_source("failed to register GGUF special tokens", source)
            })?;
        }

        Ok(Self {
            inner: Inner::HuggingFace(Box::new(inner)),
            pre_tokenizer,
            special_tokens: spec.special_tokens,
            add_bos_token: spec.add_bos_token,
            add_space_prefix: spec.add_space_prefix,
        })
    }

    pub fn pre_tokenizer(&self) -> GgufPreTokenizer {
        self.pre_tokenizer
    }

    pub fn special_tokens(&self) -> GgufSpecialTokens {
        self.special_tokens
    }

    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    /// Encode text and prepend BOS only when the GGUF metadata requested it.
    ///
    /// The plain `Tokenizer::encode` implementation does not add BOS. That
    /// keeps it aligned with `JsonTokenizer` and avoids double-BOS when a
    /// Gemma4 chat template already renders `bos_token`.
    pub fn encode_with_configured_bos(&self, text: &str) -> Result<Vec<TokenId>> {
        let mut ids = self.encode(text)?;
        if self.add_bos_token {
            let bos = self.special_tokens.bos_token_id.ok_or_else(|| {
                tokenizer_error(
                    "GGUF tokenizer requested add_bos_token but has no bos_token_id metadata",
                )
            })?;
            ids.insert(0, bos);
        }
        Ok(ids)
    }
}

impl Tokenizer for GgufBpeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<TokenId>> {
        match &self.inner {
            Inner::HuggingFace(inner) => {
                let encoding = inner.encode(text, false).map_err(|source| {
                    tokenizer_error_with_source("GGUF BPE encode failed", source)
                })?;
                Ok(encoding.get_ids().iter().copied().map(TokenId).collect())
            }
            Inner::SentencePiece(spm) => Ok(spm.encode(text).into_iter().map(TokenId).collect()),
        }
    }

    fn decode(&self, tokens: &[TokenId]) -> Result<String> {
        let raw: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        match &self.inner {
            Inner::HuggingFace(inner) => inner
                .decode(&raw, true)
                .map_err(|source| tokenizer_error_with_source("GGUF BPE decode failed", source)),
            Inner::SentencePiece(spm) => Ok(spm.decode(&raw)),
        }
    }
}

fn validate_spec(spec: &GgufBpeTokenizerSpec) -> Result<()> {
    if spec.tokens.is_empty() {
        return Err(tokenizer_error(
            "GGUF BPE tokenizer requires at least one token",
        ));
    }
    if spec.tokens.len() > u32::MAX as usize {
        return Err(tokenizer_error(
            "GGUF BPE tokenizer token count exceeds u32 token-id range",
        ));
    }
    if !spec.token_types.is_empty() && spec.token_types.len() != spec.tokens.len() {
        return Err(tokenizer_error(format!(
            "GGUF BPE tokenizer token_type length {} does not match token length {}",
            spec.token_types.len(),
            spec.tokens.len()
        )));
    }
    Ok(())
}

fn vocab_from_tokens(tokens: &[String]) -> Result<Vocab> {
    let mut vocab = Vocab::with_capacity(tokens.len());
    for (index, token) in tokens.iter().enumerate() {
        if vocab.insert(token.clone(), index as u32).is_some() {
            return Err(tokenizer_error(format!(
                "GGUF BPE tokenizer contains duplicate token {token:?}"
            )));
        }
    }
    Ok(vocab)
}

fn parse_merges(raw_merges: &[String]) -> Result<Vec<(String, String)>> {
    raw_merges
        .iter()
        .enumerate()
        .map(|(index, raw)| {
            let (left, right) = raw.split_once(' ').ok_or_else(|| {
                tokenizer_error(format!(
                    "GGUF BPE merge at index {index} is not two tokens separated by a space"
                ))
            })?;
            if left.is_empty() || right.is_empty() {
                return Err(tokenizer_error(format!(
                    "GGUF BPE merge at index {index} contains an empty token"
                )));
            }
            Ok((left.to_string(), right.to_string()))
        })
        .collect()
}

enum Inner {
    HuggingFace(Box<tokenizers::Tokenizer>),
    SentencePiece(Box<SpmBpe>),
}

struct AddedTokensFromMetadata {
    normal_tokens: Vec<AddedToken>,
    special_tokens: Vec<AddedToken>,
    /// Every id matched literally in text, special or user-defined.
    ids: Vec<u32>,
    /// Ids left out of decoded text (the special ones).
    skip_on_decode: Vec<u32>,
}

/// Token names llama.cpp treats as end-of-generation and promotes to control
/// tokens whatever the GGUF says (`src/llama-vocab.cpp` lines 3013-3045 at the
/// pinned tag). As control tokens they are matched literally in text and left
/// out of decoded text.
const END_OF_GENERATION_NAMES: [&str; 23] = [
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
    "[e~[",
    "<|ifm|im_end|>",
];

fn added_tokens_from_metadata(
    tokens: &[String],
    token_types: &[GgufTokenType],
    special_tokens: GgufSpecialTokens,
) -> Result<AddedTokensFromMetadata> {
    let mut seen = HashSet::new();
    let mut added_special = Vec::new();
    let mut ids = Vec::new();
    let mut skip_on_decode = Vec::new();
    for (label, id) in [
        ("bos_token_id", special_tokens.bos_token_id),
        ("eos_token_id", special_tokens.eos_token_id),
        ("unknown_token_id", special_tokens.unknown_token_id),
        ("padding_token_id", special_tokens.padding_token_id),
        ("mask_token_id", special_tokens.mask_token_id),
    ] {
        if let Some(id) = id {
            let token = token_for_id(tokens, id, label)?;
            if seen.insert(id) {
                added_special.push(AddedToken::from(token, true));
                ids.push(id.0);
                skip_on_decode.push(id.0);
            }
        }
    }

    let mut added_normal = Vec::new();
    for (index, token_type) in token_types.iter().enumerate() {
        let id = TokenId(index as u32);
        if seen.contains(&id) {
            continue;
        }
        let token_type = if END_OF_GENERATION_NAMES.contains(&tokens[index].as_str()) {
            &GgufTokenType::Control
        } else {
            token_type
        };
        match token_type {
            GgufTokenType::Unknown | GgufTokenType::Control => {
                seen.insert(id);
                added_special.push(AddedToken::from(tokens[index].clone(), true));
                ids.push(id.0);
                skip_on_decode.push(id.0);
            }
            GgufTokenType::UserDefined => {
                seen.insert(id);
                added_normal.push(AddedToken::from(tokens[index].clone(), false));
                ids.push(id.0);
            }
            GgufTokenType::Undefined
            | GgufTokenType::Normal
            | GgufTokenType::Unused
            | GgufTokenType::Byte => {}
        }
    }

    Ok(AddedTokensFromMetadata {
        normal_tokens: added_normal,
        special_tokens: added_special,
        ids,
        skip_on_decode,
    })
}

fn token_for_id(tokens: &[String], id: TokenId, label: &str) -> Result<String> {
    tokens
        .get(id.0 as usize)
        .cloned()
        .ok_or_else(|| tokenizer_error(format!("GGUF BPE {label}={} is outside vocab", id.0)))
}

fn tokenizer_error(message: impl Into<String>) -> OcelotlError {
    OcelotlError::Tokenizer(TokenizerError {
        message: message.into(),
        source: None,
    })
}

fn tokenizer_error_with_source(
    message: impl Into<String>,
    source: Box<dyn std::error::Error + Send + Sync>,
) -> OcelotlError {
    OcelotlError::Tokenizer(TokenizerError {
        message: message.into(),
        source: Some(source),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_spec(add_space_prefix: bool, add_bos_token: bool) -> GgufBpeTokenizerSpec {
        let mut spec = GgufBpeTokenizerSpec::new(
            [
                "<pad>", "</s>", "<s>", "<unk>", "<mask>", "H", "e", "l", "o", "He", "Hel", "Hell",
                "Hello", "Ġ", "ĠHello",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            ["H e", "He l", "Hel l", "Hell o", "Ġ Hello"]
                .into_iter()
                .map(String::from)
                .collect(),
        );
        spec.model = Some("gpt2".to_string());
        spec.pre = Some("gpt2".to_string());
        spec.special_tokens = GgufSpecialTokens {
            bos_token_id: Some(TokenId(2)),
            eos_token_id: Some(TokenId(1)),
            unknown_token_id: Some(TokenId(3)),
            padding_token_id: Some(TokenId(0)),
            mask_token_id: Some(TokenId(4)),
        };
        spec.add_space_prefix = add_space_prefix;
        spec.add_bos_token = add_bos_token;
        spec
    }

    #[test]
    fn gguf_bpe_tokenizer_encodes_byte_level_merges_without_loader_dependency() {
        let tokenizer =
            GgufBpeTokenizer::from_spec(tiny_spec(false, false)).expect("tiny spec must build");

        assert_eq!(tokenizer.encode("Hello").unwrap(), vec![TokenId(12)]);
        assert_eq!(tokenizer.decode(&[TokenId(12)]).unwrap(), "Hello");
        assert!(!tokenizer.add_space_prefix());
        assert!(!tokenizer.add_bos_token());
    }

    #[test]
    fn gguf_bpe_tokenizer_honors_add_space_prefix_metadata() {
        let tokenizer =
            GgufBpeTokenizer::from_spec(tiny_spec(true, false)).expect("tiny spec must build");

        assert_eq!(tokenizer.encode("Hello").unwrap(), vec![TokenId(14)]);
        assert_eq!(tokenizer.decode(&[TokenId(14)]).unwrap(), " Hello");
        assert!(tokenizer.add_space_prefix());
    }

    #[test]
    fn gguf_bpe_tokenizer_tracks_bos_without_adding_it_to_plain_encode() {
        let tokenizer =
            GgufBpeTokenizer::from_spec(tiny_spec(false, true)).expect("tiny spec must build");

        assert_eq!(tokenizer.encode("Hello").unwrap(), vec![TokenId(12)]);
        assert_eq!(
            tokenizer.encode_with_configured_bos("Hello").unwrap(),
            vec![TokenId(2), TokenId(12)]
        );
        assert_eq!(tokenizer.special_tokens().bos_token_id, Some(TokenId(2)));
    }

    #[test]
    fn gguf_bpe_tokenizer_uses_token_types_for_control_decode_skipping() {
        let mut spec = tiny_spec(false, false);
        spec.tokens.push("<control>".to_string());
        spec.token_types = vec![GgufTokenType::Normal; spec.tokens.len()];
        spec.token_types[15] = GgufTokenType::Control;

        let tokenizer = GgufBpeTokenizer::from_spec(spec).expect("control spec must build");

        assert_eq!(
            tokenizer
                .decode(&[TokenId(15), TokenId(12), TokenId(15)])
                .unwrap(),
            "Hello"
        );
    }

    #[test]
    fn gguf_bpe_tokenizer_uses_token_types_for_user_defined_literals() {
        let mut spec = tiny_spec(false, false);
        spec.tokens.push("<tool_call>".to_string());
        spec.token_types = vec![GgufTokenType::Normal; spec.tokens.len()];
        spec.token_types[15] = GgufTokenType::UserDefined;

        let tokenizer = GgufBpeTokenizer::from_spec(spec).expect("user-defined spec must build");

        assert_eq!(tokenizer.encode("<tool_call>").unwrap(), vec![TokenId(15)]);
        assert_eq!(tokenizer.decode(&[TokenId(15)]).unwrap(), "<tool_call>");
    }

    #[test]
    fn end_of_generation_names_are_control_tokens_whatever_their_gguf_type() {
        // llama.cpp promotes these names to control tokens, so a GGUF that
        // marks one normal still has it matched as a special token in text.
        let mut spec = tiny_spec(false, false);
        spec.tokens.push("<eos>".to_string());
        spec.token_types = vec![GgufTokenType::Normal; spec.tokens.len()];
        let tokenizer = GgufBpeTokenizer::from_spec(spec).expect("spec must build");
        assert_eq!(
            tokenizer.encode("Hello<eos>").unwrap(),
            vec![TokenId(12), TokenId(15)]
        );
        assert_eq!(
            tokenizer.decode(&[TokenId(12), TokenId(15)]).unwrap(),
            "Hello"
        );
    }

    #[test]
    fn pre_tokenizer_follows_llama_cpp_and_refuses_what_it_does_not_know() {
        use GgufPreTokenizer as P;
        assert_eq!(
            P::select(Some("gemma4"), None).unwrap(),
            P::SentencePieceBpe
        );
        assert_eq!(
            P::select(Some("gemma4"), Some("gemma4")).unwrap(),
            P::SentencePieceBpe
        );
        assert_eq!(P::select(Some("gpt2"), Some("gpt2")).unwrap(), P::Gpt2);
        assert_eq!(P::select(Some("gpt2"), Some("qwen2")).unwrap(), P::Qwen2);
        assert_eq!(P::select(Some("gpt2"), Some("qwen35")).unwrap(), P::Qwen35);
        for (model, pre) in [
            (Some("gemma4"), Some("qwen2")),
            (Some("gpt2"), None),
            (Some("gpt2"), Some("llama3")),
            (Some("llama"), None),
            (None, None),
            (None, Some("gpt2")),
        ] {
            let err = P::select(model, pre).expect_err("unknown pair must be refused");
            assert!(
                matches!(err, OcelotlError::Tokenizer(_)),
                "{model:?}/{pre:?}: {err:?}"
            );
        }
    }

    /// A letter and its combining mark merge for Qwen3.5, and are apart for Qwen2.
    #[test]
    fn combining_marks_stay_with_their_letters_for_qwen35_only() {
        // "e" and U+0301, whose bytes CC 81 are written "Ì" and "ģ" in this vocabulary.
        let tokens = ["e", "\u{cc}", "\u{123}", "e\u{cc}", "e\u{cc}\u{123}"];
        let merges = ["e \u{cc}", "e\u{cc} \u{123}"];
        let ids = |pre: &str| {
            let mut spec = GgufBpeTokenizerSpec::new(
                tokens.map(String::from).to_vec(),
                merges.map(String::from).to_vec(),
            );
            spec.model = Some("gpt2".to_string());
            spec.pre = Some(pre.to_string());
            let tokenizer = GgufBpeTokenizer::from_spec(spec).unwrap();
            tokenizer.encode("e\u{301}").unwrap()
        };
        assert_eq!(ids("qwen35"), [TokenId(4)]);
        assert_eq!(ids("qwen2"), [TokenId(0), TokenId(1), TokenId(2)]);
    }

    #[test]
    fn gguf_tokenizer_without_a_known_scheme_does_not_build() {
        let mut spec = tiny_spec(false, false);
        spec.pre = None;
        let err = GgufBpeTokenizer::from_spec(spec).expect_err("gpt2 without pre must fail");
        assert!(format!("{err}").contains("pre-tokenizer"), "{err}");
    }

    #[test]
    fn gguf_bpe_tokenizer_skips_registered_special_tokens_on_decode() {
        let tokenizer =
            GgufBpeTokenizer::from_spec(tiny_spec(false, false)).expect("tiny spec must build");

        assert_eq!(
            tokenizer
                .decode(&[TokenId(2), TokenId(12), TokenId(1)])
                .unwrap(),
            "Hello"
        );
    }

    #[test]
    fn gguf_bpe_tokenizer_rejects_mismatched_token_type_lengths() {
        let mut spec = tiny_spec(false, false);
        spec.token_types = vec![GgufTokenType::Normal];

        let err = GgufBpeTokenizer::from_spec(spec)
            .expect_err("token_type length mismatch must be rejected");

        match err {
            OcelotlError::Tokenizer(tokenizer) => assert!(
                tokenizer.message.contains("token_type length"),
                "unexpected tokenizer error: {tokenizer}"
            ),
            other => panic!("expected tokenizer error, got {other:?}"),
        }
    }

    #[test]
    fn gguf_token_type_rejects_unknown_raw_values() {
        let err = GgufTokenType::from_gguf_i32(99).expect_err("unknown type must reject");

        match err {
            OcelotlError::Tokenizer(tokenizer) => assert!(
                tokenizer.message.contains("token_type value 99"),
                "unexpected tokenizer error: {tokenizer}"
            ),
            other => panic!("expected tokenizer error, got {other:?}"),
        }
    }

    #[test]
    fn gguf_bpe_tokenizer_rejects_duplicate_tokens_before_hashmap_overwrite() {
        let spec = GgufBpeTokenizerSpec::new(
            vec!["<unk>".to_string(), "H".to_string(), "H".to_string()],
            vec![],
        );

        let err =
            GgufBpeTokenizer::from_spec(spec).expect_err("duplicate vocab token must be rejected");

        match err {
            OcelotlError::Tokenizer(tokenizer) => assert!(
                tokenizer.message.contains("duplicate token"),
                "unexpected tokenizer error: {tokenizer}"
            ),
            other => panic!("expected tokenizer error, got {other:?}"),
        }
    }

    #[test]
    fn gguf_bpe_tokenizer_rejects_malformed_merge_strings() {
        let spec = GgufBpeTokenizerSpec::new(
            vec!["<unk>".to_string(), "H".to_string(), "e".to_string()],
            vec!["He".to_string()],
        );

        let err = GgufBpeTokenizer::from_spec(spec).expect_err("malformed merge must be rejected");

        match err {
            OcelotlError::Tokenizer(tokenizer) => assert!(
                tokenizer.message.contains("not two tokens"),
                "unexpected tokenizer error: {tokenizer}"
            ),
            other => panic!("expected tokenizer error, got {other:?}"),
        }
    }

    #[test]
    fn gguf_bpe_tokenizer_rejects_special_token_id_outside_vocab() {
        let mut spec = GgufBpeTokenizerSpec::new(vec!["<unk>".to_string()], vec![]);
        spec.special_tokens.unknown_token_id = Some(TokenId(9));

        let err = GgufBpeTokenizer::from_spec(spec).expect_err("bad special ID must be rejected");

        match err {
            OcelotlError::Tokenizer(tokenizer) => assert!(
                tokenizer
                    .message
                    .contains("unknown_token_id=9 is outside vocab"),
                "unexpected tokenizer error: {tokenizer}"
            ),
            other => panic!("expected tokenizer error, got {other:?}"),
        }
    }
}
