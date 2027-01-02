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
