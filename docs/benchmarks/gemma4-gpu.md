# Gemma4 on the GPU: speed and memory

*Measured 2026-12-22 to 26. RTX 4080 SUPER 16 GB (driver 617.14), i9-14900KF, Windows 11, CubeCL 0.10
up to 22fcbc4 and 0.11.4 from 9af42e9,
unsloth `gemma-4-E4B-it-Q4_K_M.gguf` and `-Q8_0.gguf` (SHA-256 in `fixtures/gemma4/llama_cpp_reference.json`).*

## Writing

Tokens written a second after a text of the given length, one row at a time through the key/value cache
(1b7c096). ocelotl: one run of 60 s for each number. llama.cpp b11606: 16 times 512 tokens, 55 to 87 s.

| | after 128 | after 1,024 | after 4,096 |
|---|---:|---:|---:|
| **ocelotl, CUDA, Q4_K_M** | **93.0** | **88.9** | **76.9** |
| llama.cpp CUDA, Q4_K_M | 149.9 | 148.6 | 144.8 |
| **ocelotl, Vulkan, Q4_K_M** | **75.6** | **71.4** | **65.7** |
| llama.cpp Vulkan, Q4_K_M | 141.6 | 137.1 | 132.0 |
| **ocelotl, CUDA, Q8_0** | **72.5** | **69.1** | **61.6** |
| llama.cpp CUDA, Q8_0 | 102.8 | 102.3 | 100.3 |
| **ocelotl, Vulkan, Q8_0** | **61.4** | **59.5** | **54.8** |
| llama.cpp Vulkan, Q8_0 | 99.2 | 97.3 | 94.6 |

**llama.cpp writes 1.4 to 2.0 times as fast.** ocelotl also loses more as the text grows: 11 to 17% from 128
to 4,096 tokens, against 2 to 7%. Before the cache every token was a whole pass over the text.

- Without `place_for_good`, which on CUDA sets the weights aside from the allocator's search, CUDA writes
  up to 8% slower. On Vulkan it slows prompts by about 12% and helps writing by 1 to 4%, so it is off there.
- A product for one row needs a kernel made for few rows: an unpacked 2,560 by 256 one took 35 us on the
  kernel for prompts and 6 us on its own, on CUDA.

**On an AMD card** (RX 6600 8 GB, ROCm 7.2.4 and RADV, Linux, 805029e, Q4_K_M, runs of 60 s: two on ROCm,
which agree, and one on Vulkan; llama.cpp not measured):

| | after 128 | after 1,024 | after 4,096 |
|---|---:|---:|---:|
| ocelotl, Vulkan | 30.0 | 28.2 | 25.0 |
| ocelotl, ROCm | 24.6 | 23.8 | 21.9 |
| ocelotl, ROCm, before 805029e (two runs, the lower) | 17.7 | 14.2 | 15.4 |
| ocelotl, Vulkan, 4119c84 (two runs) | 29.7 | 28.0 | 24.8 |
| ocelotl, ROCm, 4119c84 (two runs, the lower) | 24.9 | 24.1 | 22.2 |

- **Never pass a launch a number that changes with every token.** On ROCm CubeCL keeps a device buffer for each
  distinct set of arguments, up to 4,096 of them, and every small allocation searches past them. The position
  was such an argument, so each token left 8 buffers behind and a step grew from 41 to 70 ms. It now sits in a
  buffer that a token's launches share (805029e). CUDA and Vulkan are as fast as before.
- Prompts are slow (1b7c096): 4,096 tokens took 59.5 s on ROCm and 34.6 s on Vulkan, one pass each, which may include
  compiling the kernels. This card has no tensor cores, so the products run in f32.
- At most 5.26 GB of the card's memory was in use.

## Prompts

| 1,024-token prompt, Q4_K_M | average tokens/s | over |
|---|---:|---|
| llama.cpp b11606 CUDA | 9,864 | 400 prompts, 41 s |
| llama.cpp b11606 Vulkan, NVIDIA's own matrix extension | 9,216 | 350 prompts, 39 s |
| llama.cpp b11606 Vulkan, `VK_KHR_cooperative_matrix` only | 6,697 | 250 prompts, 38 s |
| **ocelotl, CUDA** (d570107) | **6,031 and 6,086** | two runs of 60 s |
| **ocelotl, Vulkan** (abb7b88, the same kernels) | **4,993 to 5,244** | seven runs of 120 s |

**llama.cpp is 1.6 times as fast on CUDA and 1.8 times on Vulkan.** It ran with flash attention off. Q8_0
read as fast as Q4_K_M at 1b7c096 and was not timed since. The logits are bit-identical to 9966149's on all
16 gate chunks, for both files on both runtimes. On an RX 6600 prompts are as fast as before:
65 tokens/s on ROCm and 113 on Vulkan, two runs of 60 s each at c0bf64c and at d570107.

On Vulkan a pass is now and then slightly wrong: see [known issues](../known-issues.md).

- At 22fcbc4 peak VRAM above idle was about 4.8 GB on CUDA and 4.9 GB on Vulkan. The weights alone are
  2.8 GB. llama.cpp CUDA used 3.8 GB in its `llama-perplexity` gate run.
- ocelotl's time ends with the last position's logits on the host. The first pass, which compiles the
  shaders, is not counted.
- At 22fcbc4 about 80 to 95 ms of each pass, a third of it on CUDA, goes on preparing the embeddings and producing the logits, much of it
  on the CPU.

| what changed | CUDA | Vulkan |
|---|---:|---:|
| CUDA support (cfa974c, 6f9319f) | 2,513 | about 1,546 to 1,599 |
| RMS norm with a workgroup per row (d5bc6ae) | 2,915 | 1,609 |
| attention as scores, softmax and values (22fcbc4) | 3,658 | 1,832 |
| CubeCL 0.11.4 (9af42e9), two runs | 3,957 and 4,034 | 1,875 and 1,892 |
| fused small operations and new kernels for the unpacked projections (1b7c096) | 4,730 | 2,050 |
| workgroup matrices and a short queue on Vulkan, embeddings sent packed, smaller blocks, faster unpacking (d570107) | 6,059 | 5,187 |

The CubeCL row was measured on a quieter machine: the same session gave 22fcbc4 3,912 to 3,994 on CUDA and
about 1,895 on Vulkan. So the CubeCL move changed the speed by a few percent at most.

A layer's attention at 1,024 rows went from 1.6 to 0.3 ms with a window of 512, and from 4.4 to 0.6 ms
without one. The old kernel recomputed every softmax weight for every output column.

## Vulkan slows down when its queue is deep

Queue a whole prompt at once and, after about ten seconds of steady work, the device runs about ten times
slower for seconds at a time. Waiting for it every seven layers (`drain_long_queue`) prevents most of that:

| Vulkan, 1,024-token prompt, development build, 60 s | whole prompt queued | waiting during the prompt |
|---|---:|---:|
| matrices per workgroup, `VK_NV_cooperative_matrix2` | 1,046 | 3,350 to 3,710 |
| one tile per plane, `VK_KHR_cooperative_matrix` | about 2,000 | about 2,000 |

- CUDA does not slow down, and waiting costs it about 2%, so it does not wait.
- An earlier version of this page blamed the KHR extension, because every faster kernel written with it
  stalled. The kernel on NVIDIA's own extension stalls the same way when the queue is deep. Faster KHR
  kernels have not been tried again with a short queue.
- Why a deep queue does this is not known. Unpacking, memory reuse and a busy desktop were ruled out.

**So judge a GPU kernel on at least 45 s of steady work.** An early version of the faster kernel looked
twice as fast in a benchmark of a few seconds.

## Commands

```text
llama-bench -m <gguf> -ngl 99 -p 0 -n 512 -d 128,1024,4096 -fa 0 -r 16
OCELOTL_GEMMA4_GGUF_PATH=<gguf> cargo test --release -p ocelotl-models \
  --features cubecl-cuda --test gemma4_device_cache cached_decode_timing -- --ignored --nocapture
llama-bench -m <gguf> -ngl 99 -p 1024 -n 0 -b 1024 -ub 512 -fa 0 -r 400
GGML_VK_DISABLE_COOPMAT2=1 llama-bench ...        # the KHR-only row
OCELOTL_GEMMA4_GGUF_PATH=<gguf> cargo test --release -p ocelotl-models \
  --features cubecl-cuda --test gemma4_device_timing -- --ignored --nocapture
```
