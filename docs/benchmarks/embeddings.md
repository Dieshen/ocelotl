# Text embeddings: accuracy and speed against llama.cpp

*Last updated: 2026-12-22*

Cortex: Ryzen 7 7840HS, Radeon RX 6600. llama.cpp v1.2.0 (7b923e6).

## Accuracy

`tools/embedding-parity.py`, 16 texts: several scripts, code, prefixed queries,
and two long documents, up to 1,664 tokens. EmbeddingGemma ran 14, up to 31
tokens, because its sliding window is not applied past 512. Every run also ranked
the documents in the same order as llama.cpp for all five queries.

| Model | File | Worst cosine, CPU | Worst cosine, GPU (Vulkan) |
|---|---|---:|---:|
| Harrier 270m | F32 | 0.9999999 | 0.9999997 |
| Harrier 0.6b | F32 | 0.9999999 | 0.9999999 |
| EmbeddingGemma 300m | F32 | 0.9999999 | 0.9999998 |
| pplx-embed 0.6b | F16 | 0.9999981 | 0.9999981 |

Harrier 270m from its BF16 file scores 0.9999926. The same weights as F32 score
0.9999999, so compare F32 with F32 before looking for a bug.

Three deliberate mistakes in Harrier 270m, to show that the check notices:

| Mistake | Worst cosine |
|---|---:|
| 10,000 RoPE base on 5 of 6 layers, as EmbeddingGemma has | 0.748 |
| Bidirectional attention | 0.744 |
| Mean pooling | 0.427 |

**Take token ids from `llama-embedding --verbose-prompt`, not `llama-tokenize`.**
For the Qwen3 vocabulary `llama-tokenize` leaves out the final EOS that
`llama-embedding` adds. Harrier is pooled from that token, and without it the
cosine was 0.40 at worst with nothing wrong in the model.

## Speed

F32, milliseconds per text, 2026-12-22 evening. The two programs took turns on
the same token files and the figure is the median. Both CPU columns use 8 threads,
one per core. Both GPU columns are Vulkan on the RX 6600M. Ratio above 1 means
ocelotl is faster.

| Model | Texts | ocelotl CPU | llama.cpp CPU | Ratio | ocelotl GPU | llama.cpp GPU | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| Harrier 270m | one, 16 tokens | 10.3 | 9.2 | 0.89 | 7.0 | 6.2 | 0.88 |
| Harrier 270m | one, 128 | 41.2 | 43.9 | 1.07 | 16.7 | 9.9 | 0.60 |
| Harrier 270m | one, 1024 | 395 | 426 | 1.08 | 76.7 | 50.4 | 0.66 |
| Harrier 270m | 256 of 16 | 4.37 | 4.90 | 1.12 | 0.96 | 0.68 | 0.71 |
| Harrier 270m | 64 of 128 | 35.7 | 41.6 | 1.16 | 7.59 | 5.24 | 0.69 |
| Harrier 270m | 128 mixed, mean 96 | 32.6 | 32.4 | 0.99 | 6.24 | 4.32 | 0.69 |
| Harrier 0.6b | one, 16 | 36.6 | 35.2 | 0.96 | 23.5 | 25.5 | 1.09 |
| Harrier 0.6b | one, 128 | 158 | 177 | 1.12 | 55.2 | 39.9 | 0.72 |
| Harrier 0.6b | 128 of 16 | 17.2 | 19.9 | 1.16 | 3.53 | 2.69 | 0.76 |
| Harrier 0.6b | 24 mixed, mean 79 | 115 | 112 | 0.97 | 20.5 | 14.9 | 0.73 |

Differences under about 10% are close to what this machine drifts by: one build
gave 42 and 50 ms for the same text twenty minutes apart, and llama.cpp moved with
it. Compare the programs side by side or not at all.

On the GPU llama.cpp computes in 16-bit floats and ocelotl in 32-bit. Its Vulkan
build matched or beat its ROCm build in five of six cases here, so Vulkan is not
what holds ocelotl back.

llama.cpp's bulk side is `tools/bench/llama-bulk-embed.cpp`.

### Where the time was, first pass

Harrier 270m, 128 tokens, before and after:

| | Before | After | What changed |
|---|---:|---:|---|
| CPU | 271 | 49 | Attention, GELU, RoPE and norms ran on one thread and were 205 of the 271 ms. The linear microkernel needed 24 registers of 16. |
| GPU | 94 | 17.6 | RMSNorm ran one thread per row: 53 ms. In the linear, the threads of a row all read one shared-memory bank. |
| GPU, 40 texts of different lengths | 251 | 14 | The row count was compiled into the kernels, so each new length built new pipelines. The benchmarks use one length and never showed it. |

### Second pass

| | Before | After | What changed |
|---|---:|---:|---|
| CPU, one 128-token text, 0.6b | 211 | 158 | Weights are packed at load into panels read straight through, in place of dot products along rows. |
| CPU, 64 texts of 128 | 50 | 35 | Each thread takes whole texts; splitting one text over the pool spends the rest waiting. |
| GPU, 256 texts of 16 | 13.1 | 0.96 | Texts run end to end in one pass, without padding. |
| GPU, one 16-token text | 12.3 | 7.0 | Few rows wait on memory, so they get many small workgroups that each load more at once. |

GPU tiles were first tuned by timing one matrix over and over. That reads it from
cache, and it chose a tile that made the real model slower at 128 tokens.

The figures first published here labelled ocelotl's CPU rows "8 threads". They
ran on 16: `RAYON_NUM_THREADS` does not reach the backend's own pool.

## 8-bit weights

Load a Q8_0 GGUF and its linears and word table stay in 8 bits. Make one from an F32
file with `llama-quantize model-f32.gguf model-q8_0.gguf Q8_0`.

CPU, milliseconds per text, 2026-12-23, programs taking turns, 8 threads each:

| Model | Texts | F32 | Q8_0 | llama.cpp Q8_0 |
|---|---|---:|---:|---:|
| Harrier 270m | one, 16 tokens | 10.3 | 6.4 | 5.5 |
| Harrier 270m | one, 128 | 39.8 | 25.8 | 34.1 |
| Harrier 270m | one, 1024 | 401 | 288 | 364 |
| Harrier 270m | 256 of 16 | 4.33 | 2.00 | 3.94 |
| Harrier 270m | 64 of 128 | 35.8 | 17.5 | 33.6 |
| Harrier 270m | 128 mixed | 31.9 | 15.4 | 26.2 |
| Harrier 0.6b | one, 128 | 158 | 82 | 125 |
| Harrier 0.6b | 128 of 16 | 17.3 | 7.7 | 14.5 |
| Harrier 0.6b | 24 mixed | 113 | 53 | 81 |

The process peaked at 304 MB with Harrier 270m, against 1,315 MB in F32.

This needs VNNI: AVX-512 VNNI, tested here, or AVX-VNNI, **not yet tested**. Inputs are
then rounded to 8 bits too, as llama.cpp does. Without VNNI the weights are widened to
f32 as they are read, which saves the memory but should run at about the F32 speed.

**On the GPU it saves memory and not time**: within 8% of F16 either way, except one
128-token text on 0.6b, 45.6 ms against 58.0. llama.cpp's Q8_0 is 1.1 to 2.1 times faster
than ours there. It multiplies bytes with an integer dot instruction. CubeCL 0.10
returns that instruction's sum in 8 bits, where it overflows; 0.11.4 has `dp4a`, which
does not.

**Accuracy** on 400 real paragraphs, against ocelotl's F32 of the same model:

| | Mean cosine | Same best match | Top-10 overlap |
|---|---:|---:|---:|
| 270m, ocelotl CPU | 0.99972 | 390 | 0.979 |
| 270m, llama.cpp CPU | 0.99972 | 388 | 0.977 |
| 0.6b, ocelotl CPU | 0.99980 | 387 | 0.977 |
| 0.6b, llama.cpp CPU | 0.99980 | 389 | 0.972 |
| pplx, ocelotl CPU | 0.99904 | 386 | 0.974 |
| pplx, llama.cpp CPU | 0.99904 | 388 | 0.975 |
| pplx, ocelotl GPU | 0.99927 | 391 | 0.983 |

For Harrier the two programs agree with each other to a mean cosine of 0.9999. pplx is
more sensitive to rounding its inputs: the two differ by up to 0.0022 on single texts, and
neither is closer to F32. The GPU keeps inputs in floating point and is closer than both.
EmbeddingGemma was only checked against llama.cpp, on 14 texts: 0.9997 at worst. Do not mix vectors from
F32 and Q8_0 files in one index without testing it.

## 16-bit on the GPU

`load_with_precision(path, Precision::F16)` stores the weights as f16. F32 is the
default. Milliseconds per text, Harrier 270m, Vulkan on the RX 6600M:

| Texts | F32 | F16 | llama.cpp |
|---|---:|---:|---:|
| one, 16 tokens | 7.1 | 5.9 | 6.2 |
| one, 128 | 17.2 | 14.5 | 9.9 |
| one, 1024 | 77.4 | 69.7 | 50.8 |
| 256 of 16 | 0.93 | 0.86 | 0.68 |
| 64 of 128 | 7.36 | 6.84 | 5.27 |
| 128 mixed | 6.17 | 5.40 | 4.34 |

Worst cosine against llama.cpp's CPU over the 16 texts: 0.9999997 for Harrier 270m
and EmbeddingGemma, 0.9999999 for Harrier 0.6b, 0.9999995 for pplx. Over 400 real
paragraphs, F16 and ocelotl's own CPU chose the same best match for 398 (F32: 397).

llama.cpp is 1.1 to 1.6 times faster with `GGML_VK_DISABLE_F16` unset than set, and
without f16 it is slower than ocelotl's F32 in bulk. Like llama.cpp, ocelotl keeps
sums in f32. Summing in f16 was faster still, 5.7 ms at 64 texts of 128, but the
cosine fell to 0.99986 and pplx overflowed.

## ROCm

`cubecl-hip` does not run on ROCm 7.2.4 on this machine: CubeCL 0.10 allocates with
`hipMallocAsync`, which returns out-of-memory for 4 KiB with 8 GB free. `hipMalloc`
succeeds. A 15-line C program shows the same. It worked on ROCm 6.4.1.

Tried on 2026-12-22 with `hipMallocAsync` and `hipFreeAsync` replaced by the plain
calls in a local copy of `cubecl-hip` 0.10:

- All four embedders match llama.cpp, and 41 of 41 device tests pass one at a time.
- **With tests on many threads, some fail with wrong values in most runs**: 10 of 12
  at the default thread count, none of 12 with one thread or two. Do not use this
  backend from several threads. The cause is not known. It is not the frees: with
  nothing freed, 7 of 12 runs still failed. CubeCL's CUDA backend passed 25 of 25
  parallel runs on an RTX 4080 SUPER.
- Speed is close to Vulkan: 6.50 against 6.84 ms at 64 texts of 128 in F16, and
  7.35 against 5.94 for one of 16.

CubeCL 0.11.4 uses `hipMalloc` itself. Its HIP backend also downloads a prebuilt
LLVM while building, with the checksum fetched from the same server, so moving to it
is a decision and not a routine update. Until then use `cubecl-vulkan`.
