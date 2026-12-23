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

One 128-token text, F32, milliseconds per text. CPU rows use 8 threads. ocelotl
rows are the median of three runs, llama.cpp rows the mean of `llama-bench -embd 1`.

| Model | ocelotl, one text | ocelotl, 8 at once | llama.cpp CPU | ocelotl Vulkan | llama.cpp ROCm |
|---|---:|---:|---:|---:|---:|
| Harrier 270m | 273.5 | 79.5 | 43.8 | 93.6 | 13.0 |
| Harrier 0.6b | 721.7 | 275.2 | 175.4 | 207.1 | 47.0 |
| EmbeddingGemma 300m | 354.8 | 91.1 | 48.6 | 203.6 | not run |

llama.cpp is faster in every column measured here. EmbeddingGemma shows the same
gap, so it belongs to the shared path and not to Harrier. The "2.4x faster on
bulk" figure in the 0.1.0 notes was measured on short sentences against an older
llama.cpp, and does not carry over to texts of this length.

## ROCm

`cubecl-hip` does not run on ROCm 7.2.4 on this machine, for any model:
`hipMallocAsync` returns out-of-memory for 4 KiB with 8 GB free, while `hipMalloc`
succeeds. A 15-line C program shows the same. It worked on ROCm 6.4.1. Use
`cubecl-vulkan`.
