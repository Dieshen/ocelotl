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
- At most 5.26 GB of the card's memory was in use at 805029e.

### Kernels for one row

*2026-12-28 and 29.* Three kernels that a written token runs were rewritten: the product with packed weights
(a0ca367), the RMS norm of one row (80a2d10) and the attention of a few rows (a43307f). The numbers above are
from before.

RX 6600M 8 GB, ROCm 7.2.4 and RADV, Q4_K_M, tokens/s. llama.cpp is 7b923e6 with flash attention. The last two
columns are two rounds taking turns with it, the others single runs of 60 s:

| after | Vulkan, before | products | norm | **attention** | llama.cpp, Vulkan |
|---|---:|---:|---:|---:|---:|
| 128 | 30.4 | 37.7 | 43.4 | **47.1, 47.2** | 57.1, 57.2 |
| 1,024 | 28.7 | 35.1 | 40.0 | **46.1, 45.7** | 55.9, 55.9 |
| 4,096 | 25.4 | 30.3 | 33.6 | 43.7 (one run) | |

| after | ROCm, before | products | norm | **attention** |
|---|---:|---:|---:|---:|
| 128 | 25.1 | 38.7 | 43.6 | **45.5, 44.5** |
| 1,024 | 24.2 | 36.5 | 40.9 | **44.5, 44.4** |
| 4,096 | 22.2 | 32.0 | 35.5 | 42.3 (one run) |

RTX 4080 Laptop 12 GB, CUDA 13.0, three rounds taking turns, average tokens/s:

| after | before (421ad97) | products (a0ca367) |
|---|---:|---:|
| 128 | 50.8 | **64.1** |
| 1,024 | 48.8 | **60.8** |

The norm and the attention were timed there only together, and in a development build that also replays a
recorded token and finds the top token on the device: 84.3 to 92.3 after 128, 79.3 to 91.1 after 1,024.

**Then two small ones** (f5eb4cb): one row of Q6_K computes eight outputs in a workgroup, and the per-layer projection
stays in the file's bf16, 55 MB in place of 110, with the same results to the bit. Tokens/s, launched:

| | before (a43307f) | f5eb4cb |
|---|---:|---:|
| RX 6600M, Vulkan, writing after 1,024 | 46.1, 46.0 | **47.9, 48.0** |
| RX 6600M, ROCm, writing after 1,024 | 44.5, 44.4 | 45.3, 45.3 |
| RTX 4080 Laptop, CUDA, writing after 1,024 | 66.3, 66.1, 66.4 | 67.0, 66.4, 66.9 |
| the same, 1,024-token prompt | 6,103, 6,096 | 6,011, 6,079 |

On CUDA that is 0.8% more for writing and 0.9% less for prompts, both near the noise. For many rows the matrix is widened
to f32 for each call, so peak memory does not fall. Q6_K's time varies from run to run on Vulkan, 133 to 171 us for the
big product, and why is not known.

### A replayed step, and the top token on the device

*2026-12-29, 1c57afc.* Two things a caller has to ask for:

- `new_cache(n)?.record_steps()` records what the device does for a token and replays it for the next ones, in
  one call in place of about 900. The logits are the same to the bit.
- `extend_top` returns the token with the largest logit, found on the device, in place of all 262,144 logits.

RTX 4080 Laptop, CUDA, Q4_K_M, average tokens/s after 128 tokens, three rounds taking turns (8a81501, before the
new norm and attention):

| | tokens/s | median step |
|---|---:|---:|
| launched, all logits | 64.2 | 15.5 ms |
| replayed, all logits | 70.3 | 14.3 ms |
| **replayed, top token** | **84.6** | 11.9 ms |

With all kernels, both of these, and llama.cpp b13368 (CUDA, `-fa 1`) taking turns with it at 1,024:

| after | ocelotl | llama.cpp | |
|---|---:|---:|---|
| 128 | 92.3 | 97.6 | three rounds; llama.cpp's from another session |
| **1,024** | **91.1** | **96.3** | three rounds taking turns: 0.95 of its speed |
| 4,096 | 86.9 | 94.9 | one run each |

- **The top token saves more than the time it takes to read the logits.** While the host copies and searches them
  the GPU waits, 1.5 ms or so. This laptop then lowers the card's power limit from 105 to 80 W, and the whole token
  gets slower. A card with a fixed limit should gain only the wait.
- With `extend` and sampling on the host that wait is still there; `extend_best`, below, is for that.
- On an RX 6600M the top token on the device brings 47.0 to 49.9 on Vulkan and 45.5 to 47.2 on ROCm (after 128, one
  run each). Replaying is worth 1.5 to 2% there, so leave it off. On NVIDIA's Vulkan neither was timed.
- While a step is being recorded, once for each cache and for some milliseconds, work of another thread fails with an
  error if it shares one of CubeCL's 128 device streams with the cache. That takes 128 threads that have used the
  device. So it is off by default.

### The best tokens on the device, for a sampler

*2026-12-29, f7d564e.* `extend_best(cache, tokens, k)` returns the `k` largest logits, exactly and in order, for `k` up
to 1,024. The device sorts each group of 1,024 logits and the host merges the groups. `sample_best` in
`ocelotl-runtime` then draws from them: top-p, then the temperature, as llama.cpp does. Q4_K_M after 1,024 tokens,
60 s a run, three rounds taking turns, average tokens/s:

| | all logits | **best 40** | top token |
|---|---:|---:|---:|
| RTX 4080 Laptop, CUDA, replayed | 75.8, 75.1, 75.3 | **92.3, 91.8, 91.6** | 93.1, 92.4, 92.9 |
| RX 6600M, Vulkan, launched | 48.1, 48.0, 47.9 | **50.6, 50.2, 50.1** | 51.0, 50.7, 50.7 |

- The 40 best cost 1% more than the top one on both cards: 0.1 to 0.3 ms a token. On the RX 6600M the sort takes 0.17 ms
  of the device's time, against 0.02 for the top token.
- "All logits" is from the commit before (214ea3c), and its host only looks for the largest. A top-k over all of them
  on the host takes longer than that.
- The runs pick the largest of the 40; the time of `sample_best` itself is not in them.
- The first version merged by sorting all 10,240 candidates on the host: 0.84 ms inside a step on the RX 6600M's
  machine, and only 82.8 tokens/s on the laptop, whose power limit fell again. Using the order the groups arrive in
  takes 0.011 ms.
- On ROCm and NVIDIA's Vulkan the results were checked, not the speed.

### What made the difference

- **How a kernel reads mattered more than how much it computes.** Attention gave each thread a key of its own, so
  threads side by side read 4 KB apart. With 32 threads along one key, a head of 512 over 1,024 keys went from 187
  to 30 us on Vulkan, and on CUDA from 74 to about 34.
- The products load 16 bytes at a time, and one workgroup computes four outputs.
- The one-row norm has 512 threads where it had 64: 16.5 to 3.9 us on Vulkan. On CUDA no gain was seen.
- A benchmark that multiplies by the same matrix again and again reads it from the card's cache. Give every
  product a matrix of its own.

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
16 gate chunks, for both files on both runtimes.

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

### Signed bytes, and rows that stop early

Q4_K_M prompts multiply in signed bytes on CUDA since 5bd32b2. On the RTX 4080 SUPER, three runs of 60 s,
taking turns: 6,050, 6,035 and 5,973 tokens/s before (eea95ec), 7,352, 7,393 and 6,662 with it.

Since baf675d the last 18 of 42 layers run only for the rows whose logits are asked for. That is measured on
another card so far, an RTX 4080 Laptop (12 GB, driver 581.80, CUDA 13.0), CUDA, 60 s a run, taking turns:

| 1,024-token prompt, average tokens/s | round 1 | round 2 | round 3 |
|---|---:|---:|---:|
| before both (eea95ec) | 1,766 | 1,671 | 1,658 |
| signed bytes (5bd32b2) | 2,387 | 2,286 | 2,320 |
| the same, after a refactor (b64cbb0) | 2,492 | 2,213 | 2,251 |
| **rows stop early** (baf675d) | **3,186** | **3,225** | **3,327** |

- The laptop was throttled by heat in nearly every run (86 to 88 C), and the last build ran at 4 to 12% higher
  clocks. Read the ratios, about 1.4 for each step, and not the speeds.
- llama.cpp b11606, in the first table of this section, runs all layers for all rows. 7b923e6 skips them too, so
  a newer build is likely to be faster than that table says on CUDA.

llama.cpp b13368 on the same laptop, its official CUDA 12.4 build, averages of three rounds. ocelotl is 46ad2e0,
timed in a session of its own with a cooler card, so these are close estimates:

| Q4_K_M, average tokens/s | ocelotl | llama.cpp, `-fa 0` | llama.cpp, `-fa 1` |
|---|---:|---:|---:|
| 1,024-token prompt | 6,021 | 7,544 | **8,460** |
| writing after 128 | 50.8 | 93.8 | **97.6** |
| writing after 1,024 | 48.3 | 90.9 | **92.5** |

**So llama.cpp reads 1.4 times and writes 1.9 times as fast.** Every other llama.cpp speed on this page is without
flash attention, which is not its best.

### A shorter start, and one input scale for 64 values

*2026-12-29.* The same laptop, CUDA, Q4_K_M, a 1,024-token prompt, 60 s a run, three rounds taking turns:

| average tokens/s | round 1 | round 2 | round 3 | median pass |
|---|---:|---:|---:|---:|
| before (ed62332) | 6,148 | 6,177 | 6,127 | 167 ms |
| embedding rows sent without extra copies (988b57f) | 6,261 | 6,240 | 6,272 | 164 ms |
| **and one input scale for 64 values, not 32** (0b7f073) | **6,614** | **6,615** | **6,627** | 155 ms |

llama.cpp b13368 (`-fa 1`, `-ub 512`) read 8,725, 8,622 and 8,659 the same day, taking turns with ed62332, which got
6,285, 6,118 and 6,147. **So ocelotl went from 0.71 to about 0.76 of its speed**, the second not timed in turns.

- The first change gives the logits of before to the bit. The second changes them:
  [parity.md](../validation/parity.md) has what it costs.
- Both programs ran at the card's 80 W floor and the same clock, so power does not explain the difference.
- Where a pass goes at ed62332 (166 ms): layers 0 to 23 take 143, the start 18, layers 24 to 41 with one row 5. In those
  24 layers the products in bytes take over half, the two unpacked per-layer products 18 ms, turning the weights to
  bytes 12, and the GELU gate 9.
- Queueing the per-layer projection before the host gathers the embeddings (19bf7b4) gained nothing by itself.
- Known and not done: the per-layer products on tensor cores saved 8 to 9 ms in a test build.

### On an AMD card, without tensor cores

RX 6600M 8 GB, ROCm 7.2.4 and RADV, Linux, 2026-12-27, Q4_K_M. Two runs of 60 s for each ocelotl number,
the versions taking turns; they agree to 1 token/s.

| 1,024-token prompt, average tokens/s | Vulkan | ROCm | logits |
|---|---:|---:|---|
| before (eea95ec) | 113 | 65 | |
| the embedders' row kernel in f32 (30b9f10) | 471 | 525 | not rounded |
| **signed bytes and the integer dot instruction** (0aa2037) | **1,121** | **808** | rounded as on CUDA |
| llama.cpp 7b923e6, flash attention off, 60 prompts | 1,749 | crashed | |
| signed bytes, timed again the next day (43b4be9) | 1,134 | 811 | the same |
| **rows stop early** (baf675d) | **1,872** | **1,355** | the same |

With 4,096 tokens the last two are 1,060 and 1,816 tokens/s on Vulkan, 777 and 1,324 on ROCm. llama.cpp was not
timed again beside them, and flash attention may make it faster, as it does on CUDA (above).

- So the old kernel was slow, not f32. The likely reason, not profiled: neighbouring threads read the same bank
  of shared memory, which the embedders' kernel is laid out to avoid.
- f16 in place of f32 in that kernel gave 501 and 549, too little for a second rounding.
- A 4,096-token prompt into an empty cache went from 36.4 to 3.9 s on Vulkan and from 62.9 to 5.3 s on ROCm,
  one pass each. That test's peak memory on ROCm fell from 7.4 to 5.4 GB; on Vulkan it stayed at 5.1.
- Writing did not change with that: a token's products are not rounded and have their own kernel.
- On ROCm, `gemma4_device_cache` runs out of memory if its three tests share a process, before this change too.
  Run them one at a time.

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
