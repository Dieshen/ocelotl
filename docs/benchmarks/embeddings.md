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

One text, F32, milliseconds. ocelotl rows are the median of three runs and
llama.cpp rows the mean of `llama-bench -embd 1`, on an idle machine. Both CPU
columns use 8 threads, one per core. ocelotl's GPU column is Vulkan, llama.cpp's
is ROCm.

| Model | Tokens | ocelotl CPU | llama.cpp CPU | ocelotl GPU | llama.cpp GPU |
|---|---:|---:|---:|---:|---:|
| Harrier 270m | 16 | 12.0 | 10.0 | 13.1 | 9.0 |
| Harrier 270m | 128 | 49.0 | 43.7 | 17.6 | 13.6 |
| Harrier 270m | 1024 | 467 | 424 | 99.4 | 52.4 |
| Harrier 0.6b | 16 | 47.0 | 34.9 | 39.0 | 24.3 |
| Harrier 0.6b | 128 | 208 | 177 | 60.1 | 47.4 |
| Harrier 0.6b | 1024 | 2061 | 1733 | 394 | 188 |
| EmbeddingGemma 300m | 16 | 13.2 | 9.9 | 15.8 | 9.4 |
| EmbeddingGemma 300m | 128 | 51.7 | 48.1 | 19.5 | 16.0 |

llama.cpp is still faster everywhere. It uses AVX-512 on this CPU; ocelotl uses
AVX2, because Rust's AVX-512 intrinsics need 1.89 and the MSRV is 1.85.

### Where the time was

Harrier 270m, 128 tokens, before and after:

| | Before | After | What changed |
|---|---:|---:|---|
| CPU | 271 | 49 | Attention, GELU, RoPE and norms ran on one thread and were 205 of the 271 ms. The linear microkernel needed 24 registers of 16. |
| GPU | 94 | 17.6 | RMSNorm ran one thread per row: 53 ms. In the linear, the threads of a row all read one shared-memory bank. |
| GPU, 40 texts of different lengths | 251 | 14 | The row count was compiled into the kernels, so each new length built new pipelines. The benchmarks use one length and never showed it. |

The figures first published here labelled ocelotl's CPU rows "8 threads". They
ran on 16: `RAYON_NUM_THREADS` does not reach the backend's own pool.

## ROCm

`cubecl-hip` does not run on ROCm 7.2.4 on this machine, for any model:
`hipMallocAsync` returns out-of-memory for 4 KiB with 8 GB free, while `hipMalloc`
succeeds. A 15-line C program shows the same. It worked on ROCm 6.4.1. Use
`cubecl-vulkan`.
