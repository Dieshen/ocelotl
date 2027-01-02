# CubeCL 0.12: what moving from 0.11.4 takes

*Last updated: 2027-01-01. Tried on 0.12.0-pre.4, a pre-release. RX 6600M, ROCm 7.2.4 and Vulkan, Linux.
CUDA is only type-checked.*

## What changed for us

- **A buffer's length is now believed, and counts single values.** `BufferArg::from_raw_parts(handle, length)`
  on 0.11.4 ignored `length` and used the size of the buffer. Since 0.12.0-pre.3 (CubeCL #2136) the kernel sees
  `length`, also where it takes `&[Vector<f32, N>]`. A number of vectors there makes a kernel that stops at
  `out.len()` do `1/N` of its work, with no error. Gemma4 and Qwen3.5 then gave wrong or non-finite logits.
  A length past the end of the buffer panics, also for a buffer the kernel never reads.
- **Recording does nothing by itself.** `Client::capture` plans the work, then records it, and discards every
  launch until the replay. On 0.11.4 recording did the step once, so Qwen3.5 had to put its state back.
- LLVM is bundle 23.1.0-5. The GPU features need Rust 1.95. The default build still needs only 1.85.
- Smaller: `number_allocs` is `allocation_count`, `cmma::execute` takes no type arguments, `F::new` takes an `f64`.

## Results against 0.11.4

Every GPU test that passes on 0.11.4 passes, and the four embedding models give the same bits, in F32, F16
and Q8_0. Tokens a second, mean of two runs, taken in turns:

| Model, 1,024-token prompts | ROCm 0.11.4 | ROCm 0.12 | Vulkan 0.11.4 | Vulkan 0.12 |
|---|---|---|---|---|
| Gemma4 E4B Q4_K_M, prompt | 1,354 | 1,346 | 1,872 | 1,874 |
| Qwen3.5-2B Q4_K_M, prompt | 2,183 | 2,142 | 3,030 | 3,029 |
| Qwen3.5-2B, writing | 108.3 | 111.6 | 104.0 | 103.9 |
| Qwen3.5-2B, writing, replayed | 116.0 | 120.6 | 122.4 | 121.1 |

**It holds more GPU memory, and that is open.** Where passes differ in length, Gemma4 settles at more: 7.6 GB
and not 4.5 in `written_text_is_what_whole_passes_write` on ROCm, and a peak of 7.7 and not 4.5 to 5.3 in
`cached_steps_give_the_logits_of_whole_passes` on Vulkan. Nothing ran out of the card's 8 GB with one test
to a process. The cause was not looked for.

## How the lengths were checked

A copy of CubeCL reported each launch whose stated length was not the size of its buffer, while every GPU test
ran. No buffer of vectors is left in that list. Four calls state fewer values than the buffer holds, on
purpose: none of those kernels asks for that length.

## Audit of LLVM bundle v23.1.0-5

Compared with v23.1.0-4, which was [reviewed in full](cubecl-0.11.md#audit-of-what-the-build-runs-2026-12-23).

- **Linux:** all 2,381 objects are identical apart from the version stamp of Ubuntu's GCC, and so are the headers.
- **Windows:** the same files, and the same contents in every code section. Two objects hold theirs in another
  order. The rest that differs is build paths, hashes made from them, debug records and CMake's version.
  Relocations were not compared.
- The download script is new code and was read. It calls `curl` and `tar`, and still takes the hash pinned here.

| Bundle, release v23.1.0-5 | SHA-256 |
|---|---|
| `linux-x64.tar.xz` | `80fa4e25dd31346129bcef917456d284189eca1de793fafd7e9f816cb60d8fcd` |
| `windows-x64.tar.xz` | `1b799a333bffd751de9a6d02ea31740330f578db62884fa88621dde1bf8c9460` |

**Packages.** All were at least 7 days old when pinned. Their source was not reviewed.
