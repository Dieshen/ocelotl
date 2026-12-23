# Gemma4 on the GPU: prompt speed and memory

*Measured 2026-12-22 and 23. RTX 4080 SUPER 16 GB (driver 617.14), i9-14900KF, Windows 11, CubeCL 0.10
up to 22fcbc4 and 0.11.4 from 9af42e9,
unsloth `gemma-4-E4B-it-Q4_K_M.gguf` (SHA-256 in `fixtures/gemma4/llama_cpp_reference.json`).*

| 1,024-token prompt, Q4_K_M | average tokens/s | over |
|---|---:|---|
| llama.cpp b11606 CUDA | 9,864 | 400 prompts, 41 s |
| llama.cpp b11606 Vulkan, NVIDIA's own matrix extension | 9,216 | 350 prompts, 39 s |
| llama.cpp b11606 Vulkan, `VK_KHR_cooperative_matrix` only | 6,697 | 250 prompts, 38 s |
| **ocelotl, CUDA** (22fcbc4) | **3,658** | three runs of 60 s, 3,641 to 3,676 |
| **ocelotl, Vulkan** (22fcbc4) | **1,832** | three runs of 60 s, 1,817 to 1,840 |

**ocelotl is 2.7 times slower than llama.cpp CUDA on CUDA, and 5.4 times on Vulkan.**
llama.cpp ran with flash attention off.

- Peak VRAM above idle was about 4.8 GB on CUDA and 4.9 GB on Vulkan. The weights alone are
  2.8 GB. llama.cpp CUDA used 3.8 GB in its `llama-perplexity` gate run.
- ocelotl's time ends with the last position's logits on the host. The first pass, which compiles the
  shaders, is not counted.
- About 80 to 95 ms of each pass, a third of it on CUDA, goes on preparing the embeddings and producing the logits, much of it
  on the CPU.
- There is no GPU decode yet: every call runs a whole prompt.

| what changed | CUDA | Vulkan |
|---|---:|---:|
| CUDA support (cfa974c, 6f9319f) | 2,513 | about 1,546 to 1,599 |
| RMS norm with a workgroup per row (d5bc6ae) | 2,915 | 1,609 |
| attention as scores, softmax and values (22fcbc4) | 3,658 | 1,832 |
| CubeCL 0.11.4 (9af42e9), two runs | 3,957 and 4,034 | 1,875 and 1,892 |

The last row was measured on a quieter machine: the same session gave 22fcbc4 3,912 to 3,994 on CUDA and
about 1,895 on Vulkan. So the CubeCL move changed the speed by a few percent at most.

A layer's attention at 1,024 rows went from 1.6 to 0.3 ms with a window of 512, and from 4.4 to 0.6 ms
without one. The old kernel recomputed every softmax weight for every output column.

## Why Vulkan keeps the slower kernel

On CUDA a plane computes 4x4 output tiles and reads its operands from shared memory. On Vulkan the same
kernel is faster at first, then stalls:

| Vulkan, whole model, 60 s, before the changes above | average tokens/s | slowest pass |
|---|---:|---:|
| one tile per plane (used) | 1,599 | 687 ms |
| 4x4 tiles, loaded straight from the buffers | 1,395 | 2,811 ms |
| 4x4 tiles, staged through shared memory | 917 | 2,580 ms |

After 8 to 13 s of steady work a single product goes from about 1.5 ms to 19 ms, for 3 to 14 s at a time.
Memory-controller load rises from 15% to 87% while clocks, power limits and PCIe traffic stay normal. The
results stay correct, so no accuracy check sees it. llama.cpp shows the same thing, milder, when it is
limited to `VK_KHR_cooperative_matrix`, the extension CubeCL uses: 0.5 s stalls from 13 s on, and none
with NVIDIA's own extension. The cause inside the driver is not known.

**So judge a GPU kernel on at least 45 s of steady work.** An early version of the faster kernel looked
twice as fast in a benchmark of a few seconds.

## Commands

```text
llama-bench -m <gguf> -ngl 99 -p 1024 -n 0 -b 1024 -ub 512 -fa 0 -r 400
GGML_VK_DISABLE_COOPMAT2=1 llama-bench ...        # the KHR-only row
OCELOTL_GEMMA4_GGUF_PATH=<gguf> cargo test --release -p ocelotl-models \
  --features cubecl-cuda --test gemma4_device_timing -- --ignored --nocapture
```
