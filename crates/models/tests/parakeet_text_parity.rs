//! Parakeet token ids to text, checked against the reference transcript.
//!
//! The decoder returns token ids; turning them into text is the tokenizer's
//! job, and `ocelotl-tokenizer`'s `JsonTokenizer` already does it through the
//! Hugging Face `tokenizers` crate. This test pins that path to an outside
//! oracle: the token ids and the text the *reference implementation* produced
//! for the same audio (`decode/tokens.i32`, `decode/text.txt` in the parity
//! fixture directory). Scoring the tokenizer against its own output would prove
//! nothing.
//!
//! Opt-in:
//!   `OCELOTL_PARAKEET_TOKENIZER`  path to Parakeet's `tokenizer.json`
//!   `OCELOTL_PARAKEET_REF_DIR`    dir holding `decode/tokens.i32` and `decode/text.txt`

mod common;

use common::{env_path, read_i32};
use ocelotl_tokenizer::{JsonTokenizer, TokenId, Tokenizer};

#[test]
#[ignore = "needs local artifacts: set OCELOTL_PARAKEET_TOKENIZER and OCELOTL_PARAKEET_REF_DIR"]
fn reference_tokens_decode_to_the_reference_transcript() {
    let (Some(tokenizer_path), Some(ref_dir)) = (
        env_path("OCELOTL_PARAKEET_TOKENIZER"),
        env_path("OCELOTL_PARAKEET_REF_DIR"),
    ) else {
        eprintln!("skipping: set OCELOTL_PARAKEET_TOKENIZER and OCELOTL_PARAKEET_REF_DIR");
        return;
    };
    let tokenizer = JsonTokenizer::from_json_path(&tokenizer_path).expect("load tokenizer.json");
    let ids: Vec<TokenId> = read_i32(&ref_dir.join("decode/tokens.i32"))
        .into_iter()
        .map(|t| TokenId(u32::try_from(t).expect("reference token id is non-negative")))
        .collect();
    assert!(
        !ids.is_empty(),
        "reference token list is empty: nothing would be checked"
    );

    let expected = std::fs::read_to_string(ref_dir.join("decode/text.txt")).expect("read text.txt");
    let decoded = tokenizer.decode(&ids).expect("decode");

    assert_eq!(
        decoded.trim(),
        expected.trim(),
        "{} reference tokens decoded to different text than the reference implementation produced",
        ids.len()
    );
}
