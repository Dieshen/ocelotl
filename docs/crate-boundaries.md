# Crate Boundaries

The workspace uses short folder names and published crate names under the
`ocelotl-*` namespace.

## `ocelotl-core`

Owns shared types, errors, model metadata, device descriptors, dtype enums, and
small contracts that multiple crates need.

Must not own model loading, tokenizer implementations, kernel launches, runtime
scheduling, or server APIs.

## `ocelotl-loader`

Owns artifact discovery, format detection, metadata normalization, and validation
of local model files.

Must not own model execution, tokenization, request scheduling, or kernel code.

## `ocelotl-tokenizer`

Owns tokenizer traits, token ID types, text encode/decode behavior, and
chat-template rendering boundaries.

Must not own generation policy, model forward passes, or server request types
beyond reusable text/token abstractions.

## `ocelotl-kernels`

Owns portable kernel dispatch and low-level compute backend contracts. This crate
is where CPU, CubeCL, CubeK, Burn, or future backend integrations should meet a
single Ocelotl-facing kernel interface.

Must not own request scheduling, model artifact loading, or high-level model
semantics.

## `ocelotl-models`

Owns model-family implementations and model-specific forward semantics. This is
where Llama, Qwen, Mistral, Gemma, and other architecture differences belong.

Must not own file format parsing, HTTP APIs, or scheduler policy.

## Shared code and model code

So that adding a model is mostly configuration and wiring, code that more than
one model uses lives in a shared place, and a model's module keeps only what is
its own. Adopted 2026-12-13.

- **`ocelotl-kernels` exposes no model-named public items.** A kernel is named
  by what it computes (`layer_norm_scalar`, `relpos_attention_d`,
  `place_transducer`), never by the model that first needed it. Enforced by
  `ci/check-crate-boundaries.ps1`, run by `tools/verify.ps1` (so by CI), which
  first proves it can fail on a planted violation. Its allow-list holds only
  deprecated aliases, each until the release that removes it.
- **Shared frontend and evaluation code live in shared modules of
  `ocelotl-models`**, for example `ocelotl_models::audio` (reflect padding, Hann
  windows, the Slaney mel filterbank, the FFT) and `ocelotl_models::eval` (word
  error rate). Kernels stay compute; frontend
  semantics belong to the models crate.
- **A model module holds its config, the mapping from its checkpoint to its
  weights, and its model-specific wiring and pipeline order**: constants,
  framing, which shared pieces it composes, and anything only it does.
- **Extract on the second user, not speculatively.** Code used by one model
  stays in that model's module until a second model needs it; then it moves
  to a shared module in the same change that adds the second user.
- **Kernel test files** for a generic op are named by the op. Model-named
  files under `crates/kernels/tests` are shape probes and benchmarks at a
  model's sizes.

## `ocelotl-runtime`

Owns request lifecycle, model/session state, prefill/decode flow, KV cache,
sampling orchestration, cancellation, and scheduling.

Must not parse model files directly or expose transport-specific API contracts.

## `ocelotl-server`

Owns transport and API adaptation around the runtime. This includes future HTTP,
gRPC, or OpenAI-compatible endpoints.

Must not contain model-family logic or kernel-specific implementation details.

## `ocelotl`

The root crate and CLI entrypoint. It should re-export stable top-level APIs and
provide developer commands without becoming a dumping ground for implementation.
