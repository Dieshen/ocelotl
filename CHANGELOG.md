# Changelog

All notable changes to this project are documented here. This project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); pre-1.0 minor
versions may make breaking changes.

## [Unreleased]

### Added

- `qwen::Qwen35Model`: the dense Qwen3.5 text model from a GGUF, on the CPU, as a
  library type, with its tokenizer. Qwen3.5-2B Q4_K_M is the only published file it has
  run, and passes the logit gate against llama.cpp. There is no server or GPU path for it
  yet, and the CPU path is slow. See `docs/validation/parity.md`.
- Chat templates can use `raise_exception`, `loop.previtem` and `loop.nextitem`, `tojson`
  and Python's methods of strings. A template that refuses the messages is an
  `InvalidRequest` in its own words, and maps keep the order of their keys.
- **Harrier-OSS-v1 text embeddings**, 270m (`gemma::embedding::Harrier270mModel`)
  and 0.6b (`qwen::pplx_embed::Harrier06bModel`). They are the existing Gemma-3
  and Qwen3 blocks run causally and pooled from the final EOS token; the GGUF
  says which, so the existing types load all four models.
- `qwen::pplx_embed::PplxEmbedGpu`: a device path for pplx-embed and Harrier 0.6b.
- `tools/embedding-parity.py`: checks any of the four against `llama-embedding`.
- `embed_batch` on all four embedder types, CPU and GPU: texts of any lengths,
  answered in the order given.
- Q8_0 files for all four embedders. On a CPU with VNNI they run 1.4 to 2.2 times as
  fast as F32, in about a quarter of the memory. See `docs/benchmarks/embeddings.md`.
- `load_with_precision` on the GPU embedders: optional f16 weights, 7 to 20% faster.
- `ocelotl_kernels::encoder`: whole-sequence CPU stages, with device counterparts
  `rmsnorm_rows_d`, `linear_rows_d` and `attention_full_d`.
- Gemma4 on the GPU keeps keys and values between tokens: `Gemma4DeviceModel::new_cache`
  and `extend`, `Gemma4DeviceCache::truncate`. On an RTX 4080 SUPER, Q4_K_M writes 93
  tokens/s on CUDA and 76 on Vulkan, Q8_0 73 and 61. On an RX 6600, Q4_K_M writes 25 on
  ROCm and 30 on Vulkan.
- `sortformer::speaker_cache`: which earlier frames a streaming Sortformer sees again,
  the first part of speaker diarization. It keeps the frames NeMo keeps on 14 synthetic
  recordings. The network is not here yet, so it cannot tell speakers apart by itself.
- `sortformer::audio`: the log-mel that speaker diarization listens to, with the framing of
  NeMo and the filterbank of the model file.
- `cubecl-cuda` feature: the GPU kernels and the Gemma4 GPU model on CUDA. It
  needs the CUDA toolkit. Checked with Gemma4, Parakeet and the kernel tests; the
  embedders have not been checked on it.

### Performance

- Text embeddings, one 128-token text through Harrier 270m: 271 to 49 ms on the
  CPU and 94 to 18 ms on the GPU. A new text length no longer builds new GPU
  pipelines. In bulk,
  256 short texts take 4.4 ms each on the CPU and 0.96 on the GPU.
  See `docs/benchmarks/embeddings.md`.
- Q8_0 embedders on the GPU multiply bytes: 1.5 to 2.0 times as fast on Vulkan, 1.1 to
  1.4 on ROCm, 1.3 to 1.7 on CUDA. Inputs are now rounded to 8 bits, as on the CPU, which costs about one
  top-10 match in a hundred.
- Gemma4 E4B Q4_K_M prompts multiply in signed bytes on CUDA, and on Vulkan and ROCm
  devices with an integer dot instruction and no tensor cores. That is about 1.2 times
  as fast on an RTX 4080 SUPER, and 10 to 12 times on an RX 6600M. It costs a little
  accuracy; see `docs/validation/parity.md`. Q8_0 files are not rounded.
- Gemma4 Q4_K_M prompts on CUDA: 6,150 to 6,620 tokens/s on an RTX 4080 Laptop, about
  0.76 of llama.cpp's speed. Rounded inputs share a scale by 64 values there, not 32.
- `Gemma4DeviceModel::extend_best` finds the `k` most likely tokens on the device, and
  `ocelotl_runtime::sample_best` draws one of them with top-p and a temperature. With 40
  tokens it writes within about 1% of the speed of `extend_top`. Requests with a
  temperature are still refused: nothing connects them to it yet.
- `Gemma4DeviceModel::extend_top` finds the most likely token on the device, and
  `Gemma4DeviceCache::record_steps` replays a written token's launches (for CUDA, off by
  default). With both, an RTX 4080 Laptop writes 91 tokens/s after 1,024, against 96 for
  llama.cpp.
- Gemma4 writes faster, through new kernels for one row: Q4_K_M after 1,024 tokens goes
  from 29 to 46 tokens/s on an RX 6600M with Vulkan, from 24 to 44 with ROCm, and from 49
  to 61 or more on an RTX 4080 Laptop with CUDA.
- Gemma4 prompt rows skip the layers that make no keys and values unless their logits
  are asked for: about 1.4 times as fast on an RTX 4080 Laptop, CUDA.
- Before those two, a 1,024-token Q4_K_M prompt on an RTX 4080 SUPER: about 6,000 tokens/s
  on CUDA and 5,200 on Vulkan. Vulkan needs `VK_NV_cooperative_matrix2` for that; other
  devices keep the earlier kernel. See `docs/benchmarks/gemma4-gpu.md`.

### Fixed

- Parakeet on Vulkan gave empty or nonsense text, with no error, for a single window
  over 20.45 s. Its subsampler asked for more workgroups than one axis of a dispatch
  takes. Operations past that limit are now split, or return an error where they cannot
  be.

### Known issues

- On Vulkan a pass over a Gemma4 prompt is now and then slightly wrong, so the same prompt
  can give different logits. See `docs/known-issues.md`.

### Changed

- CubeCL 0.11.4 to 0.12.0-pre.4. The GPU features need Rust 1.95, and CUDA and HIP builds
  another LLVM: run `ci/pin-llvm.ps1` again. See `docs/benchmarks/cubecl-0.12.md`.
- CubeCL 0.10 to 0.11.4. The `cubecl-hip` feature gives right results again on
  ROCm 7.2.4. The GPU features need Rust 1.87. CUDA and HIP builds unpack a
  prebuilt LLVM: run `ci/pin-llvm.ps1` first. See `docs/benchmarks/cubecl-0.11.md`.
- `FullAttentionShape` gains `past`, for rows that follow earlier ones.
- `FullAttentionShape` gains `window`, a sliding window for causal attention on
  the CPU and the GPU. Gemma4's GPU path uses it.
- An embedding that is not finite is an error. It was returned before.
- `EmbeddingGemmaConfig` and `PplxEmbedConfig` gain `causal` and `pooling`, and
  `EmbeddingGemmaConfig::sliding_window` is now an `Option`.
- An embedding GGUF that states no supported `pooling_type` is refused, as is a
  sequence without its EOS when the model is pooled from it.

## [0.1.0] — 2026-07-25

First tagged release. A local, single-process Rust library for inference from
trusted local artifacts, with **no FFI** — every kernel, loader, and tokenizer
path is Rust.

### Supported

Scope is set by which surfaces have independent-reference parity evidence
captured at this commit, not by which were planned first.

**Text embeddings** — `gemma::embedding::EmbeddingGemmaModel`,
`qwen::pplx_embed::PplxEmbedModel`. Mean-pooled, L2-normalized.

- Cosine ≥ 0.9999997 vs `llama-embedding`, with full retrieval-ranking agreement.
- CPU (AVX2 + rayon): 13.1 ms/embed on bulk — **2.4× faster than llama.cpp**.
- GPU (CubeCL, WGPU or HIP/ROCm): fully device-resident forward; 5.9 ms/embed at
  batch 256, matching llama.cpp on the same card.

**Parakeet TDT 0.6B ASR** — `parakeet::model::ParakeetModel`. 16 kHz mono,
English + 24 other European languages.

- **Token-exact and frame-exact against two independent implementations**: the
  ONNX export and `parakeet.cpp`. Tokens, per-token frame indices, and text all
  identical.
- Real-time factor **0.095** on 12 threads (0.288 single-threaded), Ryzen 7 7840HS.
- Long-form chunking available with bounded degradation; see the caveat below.

### Not supported — do not present these as working

- **No network server.** M8 has not started: there is no supported endpoint,
  streaming transport, authentication, or external error contract. This is a
  library, not a service.
- **Gemma4 text generation** — deferred to 0.2.0. It executes and selects the
  same top-1 token as llama.cpp with 18–19/20 top-20 overlap, but full-logit
  parity does not meet its numeric contract. The investigation ruled out every
  specific suspect and concluded the residual is the independent-f32
  reproducibility floor, so this is a contract decision rather than a bug.
- **Gemma4 multimodal** (image/audio/video input) — unsupported.
- **Whisper ASR** — deferred to 0.2.0. It executes, but a bundle rebuilt at this
  commit diverges from a pure-greedy whisper.cpp reference by one token (26 of 27
  match). Cause unresolved.
- **Whisper timestamps and streaming**, multilingual quality claims, and any WER
  threshold — out of scope.
- **Unproved hardware backends.** GPU support is exercised on AMD RX 6600 via
  WGPU/Vulkan and HIP/ROCm. Nothing else is validated.

### Known limitations

- **Parakeet chunking is a pessimization below ~40 minutes of audio.** It is
  slower *and* less accurate than a single window at ordinary lengths (13.1 s vs
  11.5 s on a 121 s clip, for 4.2% token error). It exists to bound the attention
  score transient at extreme lengths. Use `encode_audio` unless past
  `MAX_AUDIO_SECONDS`.
- **Single-threaded frontend and decode.** Only the encoder GEMMs use the thread
  pool; the mel frontend and greedy decode do not, and are ~19% of a 12-thread run.
- **Parakeet is ~1.8× slower than `parakeet.cpp`** single-threaded. The gap is
  understood: per-head gather overhead and 576 small-GEMM launches per encode.
- **GPU is not useful for the Parakeet encoder** — measured 9–10× slower than
  threaded CPU, because an 11 s utterance is only 138 rows and cannot fill a
  device. Batched inference would change this.
- Eager dequantized fallback weights are retained beside native quantized
  sidecars in the Gemma loader; correctness-first, but the peak-memory cost must
  be bounded before that path is claimed.

### Testing

589 offline tests run by default. 43 opt-in tests cover local weights, real GPU
launch, and external reference binaries; all are env-gated and documented, so a
default `cargo test` needs no network, no weights, and no GPU.

### Licensing

`NOTICE` records third-party model weight licences, including the **CC-BY-4.0**
obligation on the Parakeet weights (attribution plus a statement of changes).
Ocelotl's own code is MIT OR Apache-2.0.
