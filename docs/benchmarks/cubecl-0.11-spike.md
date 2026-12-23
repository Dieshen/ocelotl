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
- The HIP build downloads about 320 MB of prebuilt LLVM, checked against a checksum
  from the same server. The Vulkan build does not.
- 299 new or changed packages in the lock file; wgpu goes from 29 to 30.
- Two problems in the release: `llvm-sys` must stay at 231.0.4 for HIP, and Vulkan
  needs the `cubecl/std` feature.

Not checked: Gemma 4 and Parakeet as whole models, Windows, CUDA, tensor cores.
