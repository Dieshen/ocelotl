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

GPU, milliseconds per text, RX 6600M, 2026-12-23. "Before" widened each weight to a
float, which ran at about the F16 speed. "Bytes" rounds the inputs to 8 bits as well and
multiplies with the card's integer dot instruction, as llama.cpp does:

| Model | Texts | Vulkan before | Vulkan bytes | llama.cpp Vulkan | ROCm before | ROCm bytes |
|---|---|---:|---:|---:|---:|---:|
| Harrier 270m | one, 16 tokens | 5.84 | 3.61 | 6.00 | 5.30 | 4.66 |
| Harrier 270m | one, 128 | 15.0 | 9.16 | 8.33 | 11.8 | 9.80 |
| Harrier 270m | one, 1024 | 75.6 | 47.0 | 38.4 | 69.4 | 54.9 |
| Harrier 270m | 256 of 16 | 0.94 | 0.53 | 0.48 | 0.84 | 0.65 |
| Harrier 270m | 64 of 128 | 7.43 | 4.16 | 3.61 | 6.67 | 5.12 |
| Harrier 270m | 128 real paragraphs | 4.87 | 2.73 | 2.61 | 4.39 | 3.34 |
| Harrier 0.6b | one, 16 | 14.7 | 10.1 | 14.0 | 14.9 | 11.7 |
| Harrier 0.6b | one, 128 | 45.1 | 24.1 | 24.6 | 38.2 | 29.4 |
| Harrier 0.6b | 128 of 16 | 3.66 | 1.86 | 1.94 | 3.35 | 2.49 |
| Harrier 0.6b | 24 real paragraphs | 20.7 | 10.1 | 12.0 | 19.1 | 13.9 |

ROCm gains less because CubeCL 0.11.4 writes `dp4a` out as shifts and multiplies for
LLVM. LLVM finds the hardware instruction again, but leaves about 1,300 instructions of
packing around 512 of them. Unrolled, that also took up to 10 s longer to compile at the
first embed, so on ROCm one loop stays rolled. Plain WebGPU (`cubecl-wgpu` without
`cubecl-vulkan`) has no such instruction in CubeCL and ran at half the speed with bytes,
so it still widens the weights.

CUDA gains as well. EmbeddingGemma 300M, RTX 4080 SUPER, median of three runs: one text
of 128 tokens 10.5 to 6.2 ms, one of 1,024 33.3 to 24.8, 64 of 128 2.75 to 1.97. The
kernel tests pass there; the embeddings themselves were not compared with llama.cpp.

**Accuracy** on 400 real paragraphs, against ocelotl's F32 of the same model:

| | Mean cosine | Same best match | Top-10 overlap |
|---|---:|---:|---:|
| 270m, ocelotl CPU | 0.99972 | 390 | 0.979 |
| 270m, llama.cpp CPU | 0.99972 | 388 | 0.977 |
| 0.6b, ocelotl CPU | 0.99980 | 387 | 0.977 |
| 0.6b, llama.cpp CPU | 0.99980 | 389 | 0.972 |
| pplx, ocelotl CPU | 0.99904 | 386 | 0.974 |
| pplx, llama.cpp CPU | 0.99904 | 388 | 0.975 |

On the GPU, same measure, a newer set of 400 paragraphs, all against F32 on the GPU:

| | Before: mean | top-10 | Vulkan bytes: mean | top-10 | ROCm bytes: mean | top-10 |
|---|---:|---:|---:|---:|---:|---:|
| 270m | 0.99987 | 0.986 | 0.99972 | 0.977 | 0.99972 | 0.976 |
| 0.6b | 0.99992 | 0.986 | 0.99981 | 0.976 | 0.99981 | 0.978 |
| EmbeddingGemma | 0.99992 | 0.980 | 0.99984 | 0.966 | 0.99982 | 0.967 |
| pplx | 0.99926 | 0.983 | 0.99903 | 0.976 | 0.99901 | 0.974 |

So rounding the inputs costs about one top-10 match in a hundred and puts the GPU level
with the CPU. Where that matters more than speed, use F16.

For Harrier the two programs agree with each other to a mean cosine of 0.9999. pplx is
more sensitive to rounding its inputs: the two differ by up to 0.0022 on single texts, and
neither is closer to F32.
EmbeddingGemma was only checked against llama.cpp, on 14 texts: 0.9997 at worst. Do not mix vectors from
F32 and Q8_0 files in one index without testing it.

**Texts of one to four tokens** have had other attention and norm kernels since 2026-12-29, which add in another
order. In BF16 files that moves an embedding by at most 1.6e-7 (one minus the cosine). In Q8_0 files the rounding of
the inputs magnifies it: at most 1.3e-4 for Harrier 270m, 4.5e-5 for EmbeddingGemma and 4.7e-4 for pplx. The
largest distance from ocelotl's own CPU stayed about the same, 1.9e-3 before and 2.0e-3 after; single texts moved
closer or further. That the rounding is the cause is inferred from the BF16 files, not traced. Texts of five tokens and more, and batches, are bit-identical. (RTX 3050 Ti Laptop, Vulkan and
CUDA, random tokens.)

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

`cubecl-hip` works on ROCm 7.2.4 since the move to CubeCL 0.11.4: 25 of 25 parallel
runs of the device tests pass, and the embedders agree with the CPU to 0.999999. Its
speed against Vulkan is in [CubeCL 0.11.4](cubecl-0.11.md).

CubeCL 0.10 did not run there. It allocates with `hipMallocAsync`, which returns
out-of-memory for 4 KiB with 8 GB free, and with that call replaced it gave wrong
values in 10 of 12 runs with many threads. The cause of that was not found.
