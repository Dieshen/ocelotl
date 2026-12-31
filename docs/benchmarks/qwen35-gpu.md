# Qwen3.5-2B on the GPU

Qwen3.5-2B Q4_K_M on an RTX 4080 Laptop, CUDA, 2026-12-30, unless it says otherwise. Our
numbers are
`local_qwen35_speed` in `crates/models/tests/qwen35_device.rs`; llama.cpp's are `llama-bench
-ngl 99 -b 1024 -ub 512 -fa 1`, build b13368. At least 50 s of steady work each.

In turns, each twice, in one sitting:

| tokens a second | prompts of 1,024 | written after 128 |
|---|---|---|
| 11dde3a | 10,182 | 138 |
| bda2474, fewer launches | 10,626 | 158 |
| llama.cpp b13368 | 12,375 | 240 |
| bda2474 against llama.cpp | 0.86x | 0.66x |

Earlier the same day, in turns with each other:

| tokens a second | prompts of 1,024 | written after 128 |
|---|---|---|
| b28590e, the first correct version | 6,356 | 137 |
| f347997, the device clears the state itself | 7,771 | |
| 86c2811, prompts in signed bytes | 10,203 | |

- Prompts of ours run at 105 W and llama.cpp's at 80, so at equal power the gap is wider.
  Writing is the other way round.
- This laptop gives the card 80 W, or 105 W once it is busy nearly all of the time. Clearing
  the state took 14 ms with the card idle. Without that wait a prompt became 30 ms shorter,
  because the higher limit came with it. A card with a fixed limit should gain about 14.
- The signed bytes cost some accuracy: [parity.md](../validation/parity.md).

## AMD

An RX 6600M at 00b237b, two runs each; on Vulkan in turns with llama.cpp:

| tokens a second | prompts of 1,024 | written after 128 |
|---|---|---|
| ocelotl, Vulkan | 2,361 | 102 |
| llama.cpp b13368, Vulkan | 3,021 | 125 |
| ocelotl against llama.cpp | 0.78x | 0.81x |
| ocelotl, ROCm | 1,985 | 104 |

llama.cpp's prompts had about 44 s of steady work. Its ROCm build crashed at the start.

372bbe8 takes the Q5_K layers into the signed bytes too. Prompts of 1,024, tokens a second:

| | 00b237b | 372bbe8 | llama.cpp b13368 |
|---|---|---|---|
| Vulkan, in turns with 00b237b | 2,359 | 3,054 | |
| Vulkan, in turns with llama.cpp | | 3,056 | 3,011 |
| ROCm | 1,979 | 2,190 | |

## Where the time went at b28590e

| a prompt of 1,024 | ms |
|---|---|
| matrix products: unpacking the weights | 10.9 |
| matrix products: multiplying, more than half of it feed-forward | 85.6 |
| `gated_delta_net_d` | 33.4 |
| clearing the state | 14.3 |
| SiLU gate; norms and adds; attention itself | 5.3; 5.0; 4.7 |
| everything else | about 13 |

Each stage was waited for alone, which adds 5 to 7% to the whole of 163 ms.

A written token takes 7.1 ms, of which the device needs 6.3 to 6.5. So replaying its
launches, or finding the largest logit on the device, cannot make it much shorter: the
device has to do less, or the same in fewer launches. bda2474 did the second: 14 launches
in place of 22 for a DeltaNet layer, and 6.3 ms. The first token written in a process
takes 0.1 s more.

## Tried and dropped: several tokens in one pass over a DeltaNet line

A thread can take a chunk of tokens at once: the line's products with all their keys, then
the recurrence on plain numbers, then one update of the line (commit 8f1fb5a, branch
`qwen35/delta-chunks`). It reads and writes the line once a chunk, passes every test, and is
slower everywhere. `gated_delta_net_d` for 1,024 rows, in ms:

| tokens a pass | RTX 4080 Laptop, CUDA | RX 6600M, Vulkan | RX 6600M, ROCm |
|---|---|---|---|
| one, as it is | 1.27 | 2.05 | 1.98 |
| 4 | 8.92 | 3.34 | 2.44 |
| 8 | 6.85 | 3.99 | 3.55 |

Reading and writing the line was not what took the time. Why CUDA lost so much more is not
known; the compiled kernel was not looked at.
