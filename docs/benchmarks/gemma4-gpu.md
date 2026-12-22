# Gemma4 on the GPU: prompt speed and memory

*Measured 2026-12-22 at 4e061c0. RTX 4080 SUPER 16 GB, i9-14900KF, Windows 11, CubeCL 0.10 over
WGPU/Vulkan, unsloth `gemma-4-E4B-it-Q4_K_M.gguf` (SHA-256 in `fixtures/gemma4/llama_cpp_reference.json`).*

| 1,024-token prompt, Q4_K_M | tokens/s | peak VRAM above idle |
|---|---|---|
| llama.cpp b11606 CUDA, flash attention off | 9,386 (sd 1,248, 5 runs) | 3,906 MiB |
| llama.cpp b11606 CUDA, flash attention on | 10,767 (sd 751, 5 runs) | |
| ocelotl, Vulkan | 1,515 (sd 29, 20 runs) | about 4,810 MiB |

**ocelotl is about six to seven times slower than llama.cpp here.** This is the first version that is
known to be correct, not a tuned one. It unpacks each packed matrix on every call and reads the token
embeddings on the CPU.

- Five processes gave means of 1,408 to 1,515 tokens/s. Other programs were using the CPU during all
  of them, so an idle machine may be faster. The table has the last and fastest.
- Peak VRAM above idle was 4,805 to 4,888 MiB in four of those processes and 5,314 MiB in one. The
  weights alone are 2,883 MiB; the rest is unpacked matrices, activations and the allocator's pools.
- ocelotl's time ends with the last position's logits on the host. The first pass, which compiles the
  shaders, takes 1.1 to 1.4 s and is not counted.
- There is no GPU decode yet: every call runs a whole prompt.

Commands:

```text
llama-bench -m <gguf> -ngl 99 -p 1024 -n 128 -b 1024 -ub 512 -fa 0,1 -r 5
OCELOTL_GEMMA4_GGUF_PATH=<gguf> cargo test --release -p ocelotl-models \
  --features cubecl-vulkan --test gemma4_device_timing -- --ignored --nocapture
```

llama.cpp's VRAM figure is from its `llama-perplexity` gate run (`-c 1024 -b 1024 -ub 512 -ngl 99
--flash-attn off`, f32 KV cache).
