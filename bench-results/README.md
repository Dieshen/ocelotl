# Bench results

Measurements kept with the branch that produced them. Each entry says what was
measured, on what, and whether it is a gate result or a diagnosis.

## Gemma4 Q4_K_M against llama.cpp CPU: the noise-floor gate (gate result)

**Date:** 2026-12-14. **Branch:** `gemma4/evaluate-against-noise-floor`.
**Verdict:** the KL-divergence half passes; the greedy half fails 4 of 8
prompts. The full record, the root cause of the greedy failure and the
gate's detection limit are in `docs/validation/parity.md`, Gemma4 Logit
Contract.

- `gemma4-q4-k-m-kld.json`: all 16 chunks, 8,176 scored tokens. Mean KLD
  0.013163, p99 0.125803, max 1.847646, top-1 agreement 94.924%, against the
  llama.cpp CUDA noise pair's 0.021078, 0.199631, 4.097429 and 93.652%.
- `gemma4-q4-k-m-greedy.json`: first divergence per prompt, plus every
  position where ocelotl's pick differs from llama.cpp CPU's, with ocelotl's
  lead in nats and the rank of llama.cpp's token.

**Setup:** `unsloth gemma-4-E4B-it-Q4_K_M.gguf` (sha256 `85a896a0…`), ocelotl
CPU path through `load_gemma4_text_model_from_gguf` (native Q4_K/Q5_K/Q6_K
projections and lm_head, embedding rows read from their quantized blocks),
release build, i9-14900KF. Base file: llama.cpp `b11606` CPU
`--kl-divergence-base` on `fixtures/gemma4/kld_corpus.txt`, ctx 1024.

**Instrument checks:** the KLD decoder reproduces llama.cpp's printed
`Mean PPL(base)` of 75.010019 from the base file and fails when the target
token is shifted by one position. The greedy harness matches llama.cpp CPU on
all 128 tokens of prompts 2 and 7, and diverges at exactly CUDA's token on
prompt 3.

**Cost** (the forward pass is single-threaded):

| run | wall time | peak working set | lowest free memory |
|---|---|---|---|
| KLD, 16 chunks | 21,324 s (1,318 to 1,343 s per chunk; model load 6.4 s) | 6.26 GB | 18.4 GB |
| greedy, 8 prompts | 1,333 to 1,350 s | about 5.1 GB | not sampled |

Placement matters on this hybrid CPU: a single-threaded 64-token prefill took
79.4 s on a P-core and 182.9 s on an E-core, so long runs are pinned to
P-cores.

**Earlier diagnosis, superseded:** a one-chunk run on 2026-12-13 (p99 0.0548,
top-1 94.91% on chunk 1 only) took 22.5 GB, because every projection was also
held as a dense F32 copy. Dropping those copies (#26) brought the same run to
about 6 GB with bit-identical chunk-1 numbers.
