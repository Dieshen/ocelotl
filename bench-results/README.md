# Bench results

Measurements kept with the branch that produced them. Each entry says what was
measured, on what, and whether it is a gate result or a diagnosis.

## Gemma4 Q4_K_M KL divergence against llama.cpp CPU: one chunk (diagnosis, not the gate)

**Date:** 2026-12-13. **Branch:** `gemma4/evaluate-against-noise-floor`.

**This is not the gate.** The contract (`docs/validation/parity.md`, Gemma4
Logit Contract) is defined on all 16 chunks of the corpus, 8,176 scored tokens.
The numbers below are from the first chunk only (511 tokens), run with
`OCELOTL_GEMMA4_KLD_CHUNKS=1`. The test then fails on purpose, because the gate
needs the whole corpus. The full 16-chunk run was started and stopped on request
before its first chunk finished. No gate result exists yet.

| metric | ocelotl, chunk 1 only (511 tokens) | llama.cpp CUDA noise pair, all 16 chunks (8,176 tokens) |
|---|---|---|
| p99 KL divergence | 0.0548 | 0.199631 |
| top-1 agreement | 94.91% | 93.652% |

The two columns cover different token sets, so they cannot be compared as a
margin. Chunk 1 is an easier stretch of the corpus: llama.cpp's own running
perplexity there is 42.0, against 77.2 over all 16 chunks.

- **Setup:** `unsloth gemma-4-E4B-it-Q4_K_M.gguf` (sha256 `85a896a0…`), ocelotl
  CPU path (native Q4_K/Q5_K/Q6_K projections, dense F32 for the rest),
  release build, i9-14900KF. Base file: llama.cpp `b11606` CPU
  `--kl-divergence-base` on `fixtures/gemma4/kld_corpus.txt`, ctx 1024.
- **Instrument check:** the decoder reproduces llama.cpp's printed
  `Mean PPL(base)` of 75.010019 from the same base file, and fails when the
  target token is shifted by one position.
- **Cost:** about 23 minutes wall time for model load plus one chunk, about
  22.5 GB working set. The CPU forward pass runs on one core, so a 16-chunk run
  would take roughly 6 hours.
- **Not yet measured:** mean, median, p99.9 and max KLD over the full corpus;
  the greedy per-prompt gate; the perturbed-layer sabotage of the KLD gate.
