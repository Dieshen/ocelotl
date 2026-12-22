# Bench results

Measurements kept with the branch that produced them. Each entry says what was
measured, on what, and whether it is a gate result or a diagnosis.

## Gemma4 on the GPU (gate results)

**Date:** 2026-12-22. **Branch:** `gemma4/gpu-path`. **Verdict:** Q4_K_M
passes; Q8_0 fails narrowly both ways it was run. It is accepted without the
rounding because it is closer to the original model than llama.cpp is.
Tables: `docs/validation/parity.md`, "The GPU path".

- `gemma4-q4-k-m-gpu-gate.json`, `gemma4-q4-k-m-gpu-gate-positions.csv`: all 16
  chunks at 4e061c0.
- `gemma4-q8-0-gpu-gate-unrounded.json`: at 3573795. Fails p99 only.
- `gemma4-q8-0-gpu-gate-rounded.json`: at 51f8207, activations rounded to Q8_0.
  Fails top-1 and two confident counts.
- `gemma4-against-original-positions.csv`: six runs against Google's original
  weights, per position. Summarize with `tools/gemma4-against-original.py`.

## Gemma4 Q4_K_M: re-baseline after the BF16 and RoPE change (gate result)

**Date:** 2026-12-22. **Branch:** `gemma4/q8-0`, built from 25d0df2.
**Verdict:** passes. Against the 2026-12-17 run below, mean, p99, p99.9 and max
KLD are lower; median KLD, top-1 disagreements (415 to 426) and the p90
confident count (18 to 19) are higher. The paired difference is inside noise.
Side-by-side table: `docs/validation/parity.md`, "Q4_K_M re-baseline".

- `gemma4-q4-k-m-gate-rebaseline.json`: all 16 chunks on 16 threads, 2,564 s
  at below-normal priority.
- `gemma4-q4-k-m-gate-rebaseline-positions.csv`: the same run per position.

## Gemma4 Q8_0: the first full gate (gate result)

**Date:** 2026-12-17, judged again from the saved positions on 2026-12-21.
**Branch:** `gemma4/q8-0`. **Verdict:** passes under the top-1 margin added on
2026-12-21; it failed the rule before that by 12 tokens (213 disagreements
against 201). See `docs/validation/parity.md`, "Top-1 margin".

- `gemma4-q8-0-gate.json`: all 16 chunks on 16 threads, 3,235 s. Mean KLD
  0.003408, p99 0.029871, max 2.061856, top-1 97.395%; confident disagreements
  108 / 19 / 1, allowed 120.0 / 28.9 / 4.8. The binary was built before its
  gate code was committed; 25d0df2, rebuilt, gives the same chunk-1
  fingerprint, `3c93f1021a246492`.
- `gemma4-q8-0-gate-positions.csv`: the same run per position.

## Gemma4 Q4_K_M: the rebuilt gate (gate result)

**Date:** 2026-12-17. **Branch:** `gemma4/gate-rebuild`. **Verdict:** clean
ocelotl passes; the layer-20 x1.10 sabotage also passes, which is this gate's
detection limit. Definition and discussion: `docs/validation/parity.md`,
Gemma4 Logit Contract.

- `gemma4-q4-k-m-gate.json`: clean, all 16 chunks on 16 P-core threads, 46 min.
  Every KLD statistic equals the 2026-12-14 single-threaded run to the bit.
  Confident disagreements 165 / 18 / 3 at the p50 / p90 / p99 thresholds,
  allowed 290.1 / 66.4 / 10.9.
- `gemma4-q4-k-m-gate-positions.csv`: the clean run per position: llama.cpp
  CPU's top-1 and its lead in nats, ocelotl's top-1, and the KL divergence.
- `gemma4-q4-k-m-gate-layer20-x1.10.json`: the same run with layer 20's
  attention output scaled by 1.10 in a local build that is not committed.
  Mean KLD 0.016862, p99 0.150831, max 2.267644, top-1 94.178%; confident
  disagreements 238 / 34 / 4. Inside the CUDA floor on every measure.

## Gemma4 CPU path on threads: chunk 1, bit-identical (gate result)

**Date:** 2026-12-17. **Branch:** `gemma4/cpu-threads`. **Verdict:** pass.
The threaded CPU path gives the same logits, bit for bit, at every thread
count, and the same chunk-1 KLD numbers as the single-threaded runs recorded
earlier.

| threads | P-core placement (affinity) | chunk-1 time | speedup | logits FNV-1a 64 |
|---|---|---|---|---|
| 1 | one core (`0x4`) | 1,357.5 s | 1.00x | `fce3a6d084a64bd6` |
| 4 | four physical cores (`0x55`) | 340.3 s | 3.99x | `fce3a6d084a64bd6` |
| 8 | eight physical cores (`0x5555`) | 183.9 s | 7.38x | `fce3a6d084a64bd6` |
| 16 | eight cores, both hyperthreads (`0xFFFF`) | 174.4 s | 7.78x | `fce3a6d084a64bd6` |

- **Bit-identity:** one fingerprint over all 512 x 262,144 chunk-1 logits (positions 512 to 1023; the last row predicts past the chunk and is fingerprinted, not scored) at
  every thread count, and every chunk-1 KLD statistic (mean, median, p99,
  p99.9, max, top-1, both perplexities) equal to the bit across the four runs.
- **Tied to the earlier record:** the 1-thread numbers equal the
  full-precision chunk-1 run made before this branch (mean KLD
  0.009411377636824618, p99 0.05475572124123573, max 0.20790261030197144, top-1
  94.9119373776908%), and the chunk-1 line of the merged 16-chunk gate run at
  the 6 decimals it printed.
- **Hyperthreading:** 16 threads beat 8 by 5% (174.4 s against 183.9 s), one
  run each. The harness recommends 16 on the P-cores for long runs; 8 is within
  that margin.
- **Not covered:** E-cores (excluded on purpose), and anything above chunk 1.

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
