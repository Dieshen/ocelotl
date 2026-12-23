# CubeCL 0.11.4: what the bump does

*2026-12-22. A trial in a container on Cortex (RX 6600M, ROCm 7.2.4). Not adopted.*

- `cubecl-hip` works again on ROCm 7.2.4 with no patch. 25 of 25 parallel runs of the
  41 device tests pass. A patched 0.10 failed 10 of 12.
- Harrier 270m and 0.6b match ocelotl's CPU to 0.999999 on both backends, f32 and f16.
- The kernel library's 247 tests and the ignored GPU tests pass on Vulkan.
- Vulkan speed is unchanged in bulk and 5 to 17% better for one short text. ROCm is
  up to 14% faster than Vulkan.

| Harrier 270m, ms per text | 0.10 Vulkan f16 | 0.11 Vulkan f16 | 0.11 ROCm f16 |
|---|---:|---:|---:|
| one, 16 tokens | 6.25 | 5.19 | 5.62 |
| one, 128 | 14.48 | 13.67 | 11.91 |
| 64 of 128 | 6.84 | 6.89 | 6.46 |
| 128 mixed | 5.41 | 5.42 | 5.07 |

## What it costs

- Every kernel changes: `&Array<T>` to `&[T]`, `ArrayArg` to `BufferArg`,
  `SharedMemory` to `Shared`, vector indexing to `extract`. Almost all mechanical.
- This port opens devices through `cubecl::__private::Runtime`. A real one should use
  `cubecl::Device`.
- The HIP and CUDA builds download prebuilt LLVM, 43 to 57 MB and 320 MB unpacked,
  checked against a checksum from the same server. The Vulkan build does not. See
  the audit below.
- 299 new or changed packages in the lock file; wgpu goes from 29 to 30.
- Two problems in the release: `llvm-sys` must stay at 231.0.4 for HIP, and Vulkan
  needs the `cubecl/std` feature.

Not checked: Gemma 4 and Parakeet as whole models, Windows, CUDA, tensor cores.

## Audit of what the build runs, 2026-12-23

**The Linux LLVM bundle is official LLVM.** Rebuilt from the `llvmorg-23.1.0` tag
(`ea7d852a70`) with the publisher's flags, paths and Ubuntu 22.04, with no network.
All 2,381 objects are byte-identical once the compiler's patch version stamp is
aside (Ubuntu's GCC 11.4.0 package `.3` against `.5`), and so are all the headers.
Flipping one bit in one object was caught.

**The source is the signed release.** LLVM's `llvm-project-23.1.0.src.tar.xz` and its
Windows x64 archive carry good signatures from the release manager's key,
`FFB33689 80F3E6BB 5737145A 316C56D0 64CACBA5`, as published on releases.llvm.org.
180,572 of the 180,573 source files match the commit rebuilt here. The other is a
file that Git fills in when it exports.

**The Windows bundle is inspected, not reproduced.** It needs Microsoft's compiler.
- It holds the same libraries built from the same source files as Linux, plus three
  import libraries and a precompiled-header stub in each.
- Every networking, process and crypto call in it is in the official source file of
  the same name.
- It contains no web address that our own build does not.
- All 2,372 headers are in LLVM's signed Windows release. Nine differ: the enabled
  targets and features, and the repository address.
- Every one of its 2,212 objects outside the AMD GPU libraries has a namesake there.
  The code cannot be compared: LLVM used Clang 23.1.0 and CubeCL used MSVC.

| Bundle, release v23.1.0-4 | SHA-256 |
|---|---|
| `linux-x64.tar.xz` | `c394bb1b10ac785f16d3d92d688a9343ba869f720e9cf9ca3f1abf2f401f165f` |
| `windows-x64.tar.xz` | `6639be1a76a8e48ce1bd5b698a13882a169b914c585eaa3b11fdffe62832d915` |

The build does not check these values: it trusts whatever checksum the server gives
it, and the release has no signed build record. Compare them before building, and
again after any version change, because the audit covers this version only.

**Packages.** 299 are new or changed, and 117 are compiled on Linux.
- One build script uses the network, the LLVM downloader. It does what it says.
- No new package has network code at run time.
- The published source of all 21 CubeCL crates and 11 small packages from it and
  its dependencies matches the public repositories, README copies aside. The other packages were scanned
  and not compared.
- No known advisories. All were at least 7 days old when pinned.
