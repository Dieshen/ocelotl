# Known issues

## Vulkan: the same Gemma4 prompt does not always give exactly the same logits

*Open, cause not known. Found 2026-12-24, last tested 2026-12-26.*

**Effect.** Read the same prompt twice on `cubecl-vulkan` and, now and then, nearly every logit differs in
its last digits. In the 250 or so such passes seen, the normalized mean squared error was at most 2e-6 and the
top token never changed. Two near-tied tokens could still change places, so greedy text is not guaranteed to repeat.

**What to do.** Use `cubecl-cuda` on an NVIDIA card if you need the same bits every time.

| Gemma4 E4B Q4_K_M, 1,024 tokens, RTX 4080 SUPER, driver 617.14, Windows 11 | runs with a difference | passes |
|---|---:|---|
| Vulkan, c0bf64c | 1 of 3 | 21 of 600 in that run |
| Vulkan, abb7b88 (prompts 2.6 times as fast) | 2 of 10 | 1 of about 600 in each of the two |
| CUDA | none seen | 0 of 2,110 |

A run is one process of about 600 passes. It comes in bursts: some processes show dozens, most show none.
So **count processes, not passes**, and do not take one clean run as a fix.

**Not affected, as far as tested:** prompts of 50 and 300 tokens (2,537 and 1,130 passes). Not tested: AMD
and Intel cards, Linux, Q8_0, the embedders and Parakeet.

**Ruled out:**

- The matrix kernel: c0bf64c and abb7b88 use different ones, and both do it. Matrix products alone repeated
  exactly 76,000 times.
- Missing memory flags on CubeCL's workgroup barrier. A CubeCL with them, and kernels with `sync_storage`
  instead, each still failed in 4 of 7 processes.
- Missing barriers between dispatches: by reading CubeCL 0.11.4 and wgpu 30, each dispatch gets one for
  every buffer it uses.

**Lead.** The one difference caught inside the model was in one head of one row of one layer's attention, by
6e-7 of its value, with the same inputs. That is the work of one softmax workgroup. Attention alone repeated
exactly 545,000 times, so it takes the whole model to show.

`gemma4_device_timing.rs` compares repeated passes exactly and can fail on Vulkan because of this. The
comparison stays exact.
