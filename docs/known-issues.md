# Known issues

## Vulkan: the same Gemma4 prompt does not always give the same logits

*Open. Found 2026-12-24, last updated 2026-12-26.*

**Effect.** Read the same prompt twice on `cubecl-vulkan` and, now and then, one value inside the model is
wrong. It spreads, so nearly every logit differs. In the 250 or so passes where it was measured, the normalized
mean squared error of the logits was at most 2e-6 and the top token was the same. **This is not
rounding:** where it starts, a single row can be off by up to 3%. Greedy text is not guaranteed to repeat.

**What happens.** In 21 of 23 cases taken apart, eight neighbouring threads of one workgroup lost one write to
a running sum, and went on with the value that was there before. That explains the error to about one part
in a million. The sum is private to its thread, so neither our kernel's logic nor a missing barrier can do
it. Whether the driver, its shader compiler or the card is to blame is not known.

It shows most in the 256 to 2,560 product at the end of each layer (`linear_rows_kernel`), and has also started
in attention and in the RMS norm. **The embedders use the same kernel on Vulkan and have not been tested for this.**

**What to do.** Use `cubecl-cuda` on an NVIDIA card. Taking turns with Vulkan on the same card it did not fail
in 8 runs, while Vulkan failed in 4 of 8.

| Gemma4 E4B Q4_K_M, 1,024 tokens, RTX 4080 SUPER, driver 617.14, Windows 11 | runs with a difference | passes in a run |
|---|---:|---|
| Vulkan, c0bf64c | 1 of 3 | 600 |
| Vulkan, abb7b88 | 2 of 10 | 600 |
| Vulkan, 5677e68, taking turns with CUDA | 4 of 8 (1 to 110 passes) | 615 |
| CUDA, 5677e68, taking turns with Vulkan | 0 of 8 | 710 |
| Vulkan, 5677e68, earlier the same afternoon | 4 of 10, then 0 of 5 | 610 |
| CUDA, 5677e68, beside those last 5 | 0 of 10 | 700 |

A run is one process of two minutes, five for c0bf64c. The fault comes in spells. So **count
processes, not passes**, mix in a build known to fail, and do not take a few clean runs as a fix.

Prompts of 50 and 300 tokens have not shown it (2,537 and 1,130 passes). An RX 6600 on Vulkan has not either,
in 28 passes, which is too few to say. Intel cards, Linux with an NVIDIA card, Q8_0 and Parakeet are untested.

**Ruled out:**

- One kernel or its size: two sizes of `linear_rows_kernel` failed in 4 and 5 of 10 processes.
- Temperature, power and clock on their own: runs with and without a difference had the same.
- Missing memory flags on CubeCL's workgroup barrier: with them, 4 of 7 processes still failed.
- Missing barriers between dispatches: by reading CubeCL 0.11.4 and wgpu 30, each dispatch gets one for
  every buffer it uses.

The per-layer step repeated on its own did not fail in 386,000 steps, so it takes the rest of the model
around it.

`gemma4_device_timing.rs` compares repeated passes exactly and can fail on Vulkan because of this. The
comparison stays exact.
