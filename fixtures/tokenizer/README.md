# Tokenizer fixtures

## `tiny_wordlevel.json` (M2.2)

Hand-built minimal `tokenizer.json` for testing the Ocelotl tokenizer
boundary in `crates/tokenizer/`. Three-token vocab:

| token   | id |
| ------- | -- |
| `<unk>` | 0  |
| `hello` | 1  |
| `world` | 2  |

Pre-tokenizer: `Whitespace`. Model type: `WordLevel`. Unknown token: `<unk>`.

The fixture exists because M2.2 needs to prove the Ocelotl `Tokenizer`
trait can load a real `tokenizer.json` file via the underlying
`tokenizers` crate without leaking that crate's types. A hand-built
fixture keeps the test fully deterministic and has no dependency on
external model artifacts (Qwen2.5 fixture work is M2.3).

### Pinned expectations

- `encode("hello world")` → `[TokenId(1), TokenId(2)]`
- `encode("hello unknown world")` → `[TokenId(1), TokenId(0), TokenId(2)]`
- `decode([TokenId(1), TokenId(2)])` → `"helloworld"` (no separator)

The decode result has no space between tokens because the configured
`WordPiece` decoder concatenates tokens without re-inserting whitespace.
That is the actual deterministic output of this fixture; restoring
whitespace is a function of the model-specific decoder, which the M2.3
Qwen2.5 fixture will exercise with a real BPE-style decoder.

### Regeneration

This file is hand-edited. There is no generation tool. If the schema of
the `tokenizers` crate changes in a future version (`0.23.x` is current
target), update the fields here and re-pin the IDs above. Do not
auto-format the JSON — keep the fields ordered for readability.

## `qwen2_5_basic_prompt.json` (M2.3)

Exact encode/decode round trip for the pinned Qwen2.5-0.5B-Instruct
tokenizer revision (`7ae557604adf67be50417f59c2c2f167def9a775`, see
`fixtures/manifest/qwen2_5_0_5b_instruct.json`). Small JSON record only —
the actual `tokenizer.json` (~7 MB) is **not** committed and lives under
`local-artifacts/qwen2_5_0_5b_instruct/tokenizer.json` per
`docs/artifact-preparation.md`.

### Pinned expectations

- `encode("Hello")` → `[TokenId(9707)]`
- `decode([TokenId(9707)])` → `"Hello"`

Single-token result because `Hello` is a common BPE token in the Qwen2.5
vocab; bare ASCII words at the start of input do not pre-pend a
leading-space prefix under this tokenizer's pre-tokenization. No special
tokens are added at the encode step (BOS/EOS belong to chat-template
rendering, M2.4).

### Round-trip semantics

The `decoded` field in the JSON is the source of truth for assertions —
not `input`. They happen to be equal for `"Hello"`, but pinning the
decoded form explicitly means future fixtures with non-trivial whitespace
or special-token semantics can pin a different decoded form without
changing the test code.

### Test surfaces

Two tests exercise this fixture, both in
`crates/tokenizer/tests/qwen2_5_basic_prompt.rs`:

1. `fixture_is_well_formed_and_populated` — runs by default, offline. Asserts
   the JSON parses, references the pinned SHA, and has non-empty
   `expected_token_ids` + a declared `decoded` form. Guards against
   regressing back to the placeholder shape.
2. `json_tokenizer_round_trips_qwen2_5_basic_prompt` — `#[ignore]`'d by
   default. Loads `local-artifacts/qwen2_5_0_5b_instruct/tokenizer.json`,
   encodes via `JsonTokenizer`, asserts IDs match the fixture, decodes,
   asserts decoded text matches the fixture's `decoded` field. Run with
   `cargo test -p ocelotl-tokenizer --test qwen2_5_basic_prompt -- --ignored`.

### Regeneration

If the upstream tokenizer.json changes under the pinned SHA (treated as
a breaking-change event per `docs/model-target.md`), re-run the
`#[ignore]`'d test — the failure message reports the new IDs. Update
`expected_token_ids` and `decoded` in the JSON, and bump the manifest +
`docs/model-target.md` in the same dedicated commit so
`git log -- docs/model-target.md` records every revision change.

## `gemma4_gguf_basic_prompt.json` (Post-M3 MF.6)

Exact local-backend encode/decode fixture for the pinned Gemma4 E4B IT GGUF
candidate (`bartowski/google_gemma-4-E4B-it-GGUF`, revision
`c04cb322fd63e347db759a08b6249b867488ccf8`; see
`fixtures/manifest/post_m3_model_family_targets.json`). The real GGUF file is
not committed and lives under
`local-artifacts/gemma4_e4b_it_q4_k_m/google_gemma-4-E4B-it-Q4_K_M.gguf`, or is
selected with `OCELOTL_GEMMA4_GGUF_PATH`.

### Pinned expectations

- `encode("Hello")` -> `[TokenId(9259)]`
- `encode_with_configured_bos("Hello")` -> `[TokenId(2), TokenId(9259)]`
- `decode([TokenId(9259)])` -> `"Hello"`

Plain `encode` intentionally omits BOS to match the Ocelotl `Tokenizer` trait
contract and to avoid double-BOS when a Gemma4 chat template already renders
`bos_token`. The configured-BOS helper pins GGUF `add_bos_token = true`
separately.

### llama.cpp reference harness

The fixture records the `llama-tokenize` command shape used as the external
reference target. The harness uses `--ids --no-escape --log-disable`; plain
Ocelotl `encode("Hello")` is compared to llama.cpp with `--no-bos`, while
`encode_with_configured_bos("Hello")` is compared without `--no-bos` so
llama.cpp honors the GGUF `add_bos_token` setting.

The current `llama_cpp_reference.revision` is marked `pending-local-run`
because no `llama-tokenize` binary was available locally when the fixture was
captured. Before claiming independent external parity, run the ignored harness
against a pinned llama.cpp tag/commit and update the revision field with the
actual build identity.

### Test surfaces

Three test surfaces exercise this fixture in `src/gemma4.rs`:

1. `gemma4_gguf_tokenizer_fixture_is_well_formed_and_populated` runs by
   default and verifies the fixture names the pinned GGUF revision and has
   populated ID fields plus a machine-checked llama.cpp command shape.
2. `local_gemma4_q4_k_m_gguf_tokenizer_builds_from_embedded_metadata` is
   `#[ignore]`'d by default. It extracts embedded GGUF tokenizer metadata,
   maps it through the root crate into `ocelotl-tokenizer`'s `GgufBpeTokenizer`,
   and asserts the real artifact matches the fixture.
3. `local_gemma4_q4_k_m_gguf_tokenizer_matches_llama_cpp_tokenize_reference` is
   `#[ignore]`'d by default. It runs a local `llama-tokenize` binary, parses
   the `--ids` stdout array, and compares both BOS-free and configured-BOS IDs
   against Ocelotl and the fixture.

Run the opt-in proof with:

```text
cargo test -p ocelotl local_gemma4_q4_k_m_gguf_tokenizer_builds_from_embedded_metadata -- --ignored --nocapture
cargo test -p ocelotl local_gemma4_q4_k_m_gguf_tokenizer_matches_llama_cpp_tokenize_reference -- --ignored --nocapture
```

### Regeneration

If the pinned GGUF artifact or GGUF tokenizer backend intentionally changes,
run the ignored proof against the selected artifact and update
`expected_token_ids`, `expected_with_bos_token_ids`, `decoded`, and
`llama_cpp_reference` together. This fixture is currently an Ocelotl backend
regression pin with a checked llama.cpp harness. A local llama.cpp tokenizer
binary was not available when it was captured, so the external reference proof
must still be run before claiming full tokenizer parity with llama.cpp.

## `llama_tokenize_b11606_gemma4_unsloth_q4_k_m.json` and `llama_tokenize_b11606_qwen2_ggml_vocab.json`

The GGUF tokenizer contract: 318 strings, each tokenized by the pinned
llama.cpp `b11606` `llama-tokenize` from the official CPU release asset (zip
SHA-256 verified before it ran), one process per string, with the input read
byte for byte from a UTF-8 file (`-f <file> --ids --no-escape`). One fixture is
the Gemma4 upload (`gemma-4-E4B-it-Q4_K_M.gguf`, pinned in
`fixtures/gemma4/llama_cpp_reference.json`); the other is llama.cpp's own
`models/ggml-vocab-qwen2.gguf` at the pinned commit, a vocabulary-only Qwen2
byte-level BPE. Neither GGUF is committed.

Each fixture records the flags it was made with: special tokens parsed in the
text, no escape processing, and BOS as the model asks (llama.cpp forces it on
for Gemma4; the Qwen2 vocabulary adds none). The opt-in tests in
`src/tokenizer_fixtures.rs` encode with the same behavior, so a fixture cannot
pass for the wrong reason.

Categories: multi-word text, whitespace shapes (leading, trailing, repeated
spaces, tabs, newlines, CRLF, non-breaking spaces), punctuation, numbers and
digit runs, Unicode (accents, combining marks, CJK, other scripts, emoji, ZWJ
sequences, flags), chat-template special tokens, the empty string, the eight
greedy prompts, combinations of those, `scheme-differs` (strings where
SentencePiece-style and byte-level BPE disagree, in both fixtures so the
dispatch itself is tested), and `merge-order` (runs of one repeated character,
where the BPE tie-break between equal-rank pairs decides the result; added
because none of the first 278 strings could tell it apart).

### Regeneration

Regenerate only when the pin changes. The generator verifies the release zip
and model hashes, extracts the zip into a new folder, and requires the Qwen2
vocabulary file to be unmodified at the pinned commit. Any regeneration must
show that cases kept from the previous fixture are unchanged.

## `llama_tokenize_b11606_qwen35_2b_q4_k_m.json`

The same contract for unsloth's `Qwen3.5-2B-Q4_K_M.gguf` (`pre = "qwen35"`), written by
`tools/tokenizer-fixture.py` on 2026-12-30: the Qwen2 texts above, texts with combining
marks (`marks`), which alone tell Qwen3.5's split from Qwen2's, and its own special tokens.
