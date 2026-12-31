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

## Written tokens at 5eb8860: inputs loaded once for four outputs

Tokens a second after 128, each pair in turns:

| | 6781179 | 5eb8860 | llama.cpp b13368 |
|---|---|---|---|
| Qwen3.5-2B, RTX 4080 Laptop, CUDA | 157.8 | 167.2 (0.69x) | 241 |
| Qwen3.5-2B, RX 6600M, Vulkan | 101.4 | 104.0 | 125, some hours earlier |
| Qwen3.5-2B, RX 6600M, ROCm | 103.7 | 108.2 | |
| Gemma4 E4B, RTX 4080 Laptop, CUDA, replayed | 94.3 | 95.7 (0.97x) | 98.6 |
| Gemma4 E4B, RX 6600M, Vulkan / ROCm | 48.8 / 46.2 | 49.1 / 46.6 | |

The 2B's speeds were measured on 593366b, which does the same for its shapes, bit for bit.

What led there, one row of Q4_K 2048 -> 12288 on CUDA, in us: everything 52.3; reading the
weights alone 36.8; weights and inputs without unpacking or multiplying 50.9. Every output
read all inputs again, 100 MB for 14 MB of weights. Now a thread takes four outputs side by
side, and the product takes 39.6. The products of a token went from 4.59 to 3.84 ms.

- Only where the row's units divide evenly among the threads. With some of them idle,
  Q6_K 2560 -> 512 took 16% longer on ROCm.
- One product got slower: Q4_K 6144 -> 2048 on Vulkan, by 6%.
- The first written token of a process takes 0.1 s longer, once.

Tried on the way, and dropped: other numbers of threads and outputs a workgroup (1.5% on
CUDA), and placing a weight's bits in a float in place of converting it (nothing). Unpacking
and multiplying are hidden behind the loads.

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
