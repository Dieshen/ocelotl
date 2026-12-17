//! GGUF tokenizer metadata to an ocelotl tokenizer, for any model family. The
//! tokenizer crate picks the pre-tokenization scheme from the metadata; model
//! code only checks it got the family it expects.

use std::path::Path;

use ocelotl_core::{OcelotlError, Result, TokenId, TokenizerError};
use ocelotl_loader::{GgufTokenizerMetadata, inspect_gguf_tokenizer};
use ocelotl_tokenizer::{GgufBpeTokenizer, GgufBpeTokenizerSpec, GgufSpecialTokens, GgufTokenType};

pub fn gguf_tokenizer_spec_from_metadata(
    metadata: &GgufTokenizerMetadata,
) -> Result<GgufBpeTokenizerSpec> {
    if metadata.token_types.len() != metadata.tokens.len() {
        return Err(OcelotlError::Tokenizer(TokenizerError {
            message: format!(
                "GGUF tokenizer requires token_type length {} to match token length {}",
                metadata.token_types.len(),
                metadata.tokens.len()
            ),
            source: None,
        }));
    }
    let mut spec = GgufBpeTokenizerSpec::new(metadata.tokens.clone(), metadata.merges.clone());
    spec.model = metadata.model.clone();
    spec.pre = metadata.pre.clone();
    spec.token_types = metadata
        .token_types
        .iter()
        .map(|raw| GgufTokenType::from_gguf_i32(*raw))
        .collect::<Result<Vec<_>>>()?;
    spec.special_tokens = GgufSpecialTokens {
        bos_token_id: metadata.bos_token_id.map(TokenId),
        eos_token_id: metadata.eos_token_id.map(TokenId),
        unknown_token_id: metadata.unknown_token_id.map(TokenId),
        padding_token_id: metadata.padding_token_id.map(TokenId),
        mask_token_id: metadata.mask_token_id.map(TokenId),
    };
    spec.add_bos_token = metadata.add_bos_token.unwrap_or(false);
    spec.add_space_prefix = metadata.add_space_prefix.unwrap_or(false);
    Ok(spec)
}

/// Load the tokenizer embedded in a GGUF file, whatever its family.
pub fn load_gguf_tokenizer(path: impl AsRef<Path>) -> Result<GgufBpeTokenizer> {
    let metadata = inspect_gguf_tokenizer(path.as_ref())?;
    GgufBpeTokenizer::from_spec(gguf_tokenizer_spec_from_metadata(&metadata)?)
}
