# Parakeet: where a live-sized window spends its time

*Measured 2026-12-13 at `origin/main` 6632936 + this branch's tests. i9-14900KF (8 P-cores + 16 E-cores,
32 threads), 64 GB, Windows 11, AVX2 backend, f32 safetensors weights. Serial runs on an idle machine,
best of 3 or 5 after a warm-up.*

## Why this workload

A live transcriber is fed short consecutive windows, one at a time. At 15 s that is **188 encoder rows**,
against 1,513 for the 121 s fixture the stage benchmark leads with. At this size the costs that vanish in a
long file dominate, and thread count barely matters:

| 15 s windows, 23 consecutive, 32 threads | p50 | max |
|---|---|---|
| `examples/parakeet_transcribe.rs ... 0 32 15` | 1.439 s | 1.587 s |

Reproduce: `cargo run --release -p ocelotl-models --example parakeet_transcribe -- <model.safetensors|model.gguf>
<tokenizer.json> <16k-mono.wav> 0 32 15`, and for the tables below
`cargo test --release -p ocelotl-models --test parakeet_profile -- --ignored --nocapture --test-threads=1`
(`--test-threads=1` matters: parallel tests contaminate every timing).

## Attribution of one 15 s window (`window_attribution`)

| | seconds | share |
|---|---|---|
| `decode_audio` end to end (measured, uninstrumented) | 1.305 | 100% |
| mel | 0.129 | 9.9% |
| subsample | 0.160 | 12.2% |
| encoder | 0.816 | 62.5% |
| — linears (same shapes, synthetic data) | 0.352 | 26.9% |
| — element-wise (SiLU, LayerNorm, softmax, GLU) | 0.115 | 8.8% |
| — **unattributed**: attention products, depthwise conv, transposes, allocation | **0.349** | **26.8%** |
| decode | 0.171 | 13.1% |
| between stages | 0.030 | 2.3% |

The stage split explains 97.7% of the end-to-end time. Inside the encoder, 27% is not yet attributed to an
operation; measuring it needs timers inside `encoder.rs`, which this change deliberately does not add.

## Hypotheses tested

| | Hypothesis | Result | Evidence |
|---|---|---|---|
| H1 | The encoder's per-call floor is the whole encoder on one thread below the 32-row parallel threshold | **Confirmed** | `encoder_row_sweep`: 32 threads, 31 rows 0.576 s → 32 rows 0.236 s; below 32 rows 32 threads ≈ 1 thread (0.99-1.04x). Matters for short and gap-shortened windows: 2 s is ~25 rows |
| H2 | At 188 rows the GEMMs do not scale with threads | **Confirmed, with a twist** | `gemm_shapes_scaling`: 1 thread 83-111 GFLOP/s; **8 threads 510-757**, 16 threads 433-588, 32 threads 530-770. More threads is not faster, and 16 is worse than 8 |
| H3 | Scalar element-wise work is a large fixed slice | **Partly**: 0.116 s, 8.8% of a window | `non_gemm_ops_per_window`: SiLU 0.064, LayerNorm 0.019, softmax 0.017, GLU 0.016 s |
| H4 | The static work split is paced by the E-cores | **Suggested, not proven** | H2's 8-thread peak (one thread per P-core) dropping at 16 threads is what E-core pacing predicts; an affinity run would prove it |
| H6 | Decode cost is the scalar LSTM plus redundant prediction-network calls | **Confirmed** | `decode_step_split` (11 s, 46 steps, 8 blanks): `prednet_step` 1.52 ms per call vs `joint_step` 0.087 ms; 7 of 46 steps recompute an unchanged prediction. The model `steps*(pred+joint)` explains only 66% of decode; the rest is per-step overhead |

Not tested here: H5 (per-head dispatch), H7 (mel as a direct DFT), H8 (subsample internals). Mel and
subsample together are 22% of the window and are the next cheapest targets.

## What this says to do first

1. **Decode:** the LSTM through the backend's AVX2 path, and reuse the prediction-network output after a blank.
   Prediction network is ~17x the joint per call.
2. **Thread placement:** schedule GEMM work dynamically, or default to P-core count, before tuning the kernel.
   8 threads already beats 32.
3. **Parallel threshold by work, not rows**, so short windows do not fall back to one thread.
4. **Attribute the encoder's remaining 27%** with feature-gated timers, checked against the uninstrumented total.
5. Then mel (FFT) and subsample (backend GEMM for `conv2d`).

## After moving the LSTM to the backend and reusing blank steps

Same machine and method, measured after `lstm_step` took the `KernelBackend` and `greedy_decode` stopped
recomputing the prediction network after a blank:

| | before | after | |
|---|---|---|---|
| `prednet_step` per call | 1.52 ms | 0.133 ms | 11.4x |
| decode, 11 s fixture | 0.113 s (2.45 ms/step) | 0.025 s (0.55 ms/step) | 4.4x |
| decode, 15 s window | 0.171 s | 0.056 s | |
| 15 s window end to end, 23 windows | 1.439 s p50, 1.587 s max | 1.227 s p50, 1.305 s max | -15% |
| words over the 23 windows | 1056 | 1056 | identical |

Decode parity stays token- and frame-exact. `steps * (pred + joint)` now explains only 42% of decode, so about
0.3 ms per step is outside both networks (per-step allocation, the 8,193-wide argmax): the next decode target.

## After splitting linears by columns and by work

`linear_out_by_in` used to split rows only, and only from 32 rows up. At 188 rows on 32 threads that was 24
tasks each streaming the full weight matrix (16 MB for an FFN layer), which is why 8 threads beat 32; below 32
rows the whole call ran on one thread. Now `linear_split` picks by work and shape: serial under 2^19
multiply-adds, else columns when rows < outputs (each task reads only its weight slice) and rows otherwise.
Column blocks are tile-aligned multiples of 4, about four per thread so work stealing balances P- and E-cores.
Output stays bit-identical to serial (exact across 1-12 threads; encoder parity unchanged at `3.000e-5`).

| | before | after |
|---|---|---|
| encoder at 8 rows, 32 threads | 0.191 s (same as 1 thread) | 0.079 s |
| encoder at 188 rows, 32 threads | 0.821 s | 0.685 s |
| GEMM GFLOP/s at 188 rows, 32 threads | 530-770 (below 8 threads) | 742-957 |
| linears per 15 s window | 0.352 s | 0.239 s |
| 15 s window p50 / max, 32 threads | 1.227 / 1.305 s | 1.105 / 1.165 s |
| 15 s window p50, 8 / 16 threads | | 1.190 / 1.126 s |

Remaining per window: encoder work outside the linears 0.338 s (attention products, depthwise conv,
transposes, allocation), subsample 0.160 s, mel 0.134 s, element-wise 0.117 s, decode 0.052 s.

## After running independent encoder, mel and subsample work on the pool

Everything here is independent per head, row, channel or frame, so each piece runs the unchanged serial code on
its own slice and the output stays bit-identical (thread scaling exact; encoder parity `3.000e-5`, subsample
`3.165e-7`, frontend `1.569e-4`, all unchanged; decode token- and frame-exact):

- attention heads run in parallel (each head's gather, three GEMMs, rel-shift and softmax);
- LayerNorm, SiLU and GLU in row chunks; the conv module's depthwise conv, BatchNorm and SiLU in channel chunks;
- the mel frontend computes frames in parallel (`parakeet_log_mel_on`);
- the subsampler's dense and depthwise convolutions run in output-channel chunks.

| 15 s window, 23 windows | p50 | max |
|---|---|---|
| before (column split) | 1.105 s | 1.165 s |
| heads in parallel | 1.022 s | 1.088 s |
| + row/channel element-wise | 0.860 s | 0.933 s |
| + mel frames and subsample channels, 32 threads | **0.693 s** | **0.740 s** |
| same, 24 / 16 threads | 0.758 / 0.793 s | 0.794 / 0.862 s |

Words over the 23 windows: 1056 at every step.

## Q8_0 weights from the downstream app's GGUF

`ParakeetModel::from_gguf` loads the NeMo-named GGUF a downstream live-captioning app ships, holding linears as `block_q8_0`. Same
23 windows, 32 threads, f32 and Q8_0 runs interleaved over four rounds; word error rate against the
1,415-word NOTSOFAR reference:

| 15 s window, 23 windows | p50 (median of 4 rounds) | p50 range | WER | load |
|---|---|---|---|---|
| f32 safetensors | 0.665 s | 0.657-0.669 s | 31.59% | 1.54 s |
| Q8_0 GGUF | 0.677 s | 0.667-0.684 s | 31.59% | 0.25 s |
| nemo-speech sidecar, CPU (reference) | | | 31.66% | |

Q8_0 costs no accuracy and is about 12 ms slower per window on CPU: at 8 rows and up each linear dequantizes
its weights into f32 sub-blocks on every call. Why that loses 12 ms is not yet measured. Dequantizing once at
load would trade back the memory Q8_0 saves (linear weights are 128/34 = 3.8x smaller by arithmetic; peak
working set not measured).

## Encoder stack on the GPU

`ParakeetModel::with_device_encoder` places the 24 blocks' weights on a GPU
backend once: f16 tensor-core linears on `cubecl-vulkan`, the other operations
device-resident. Each window then uploads the subsampled frames and the
position table, runs every block, and reads back once. Mel, subsample and
decode stay on the CPU. RTX 4080 SUPER, Q8_0 GGUF, the same 23 windows,
`OCELOTL_PARAKEET_ENCODER=gpu`:

| 15 s window, p50 | CPU encoder | GPU encoder |
|---|---|---|
| mel + subsample + encoder (`encode_p50_s`) | 0.617 s | 0.153 s |
| decode (difference) | 0.045 s | 0.051 s |
| **end to end** | 0.662 s | **0.204 s** (max 0.237 s) |
| first window (pipeline compilation) | 0.660 s | 0.291 s |
| WER / words | 31.59% / 1065 | 31.59% / 1065, transcript identical |

The encoder alone, including the upload and readback, is now about 66 ms. The
other 138 ms is CPU work: subsample (about 78 ms), decode (about 51 ms) and mel
(about 9 ms). To reach 0.10 s, the subsampler moves to the GPU and decode loses
its per-step overhead; the encoder itself is no longer the largest stage.

## Subsampler on the GPU

`with_device_encoder` now also places the subsampler on the GPU: the mel
features go up once, the five convolutions and the linear run there, and the
encoder takes the result without a readback. Same machine and 23 windows,
baseline `main` at 6622da9 and this change run interleaved over four rounds:

| 15 s window | before (CPU subsample) | after (GPU subsample) |
|---|---|---|
| end to end p50, median of 4 rounds (range) | 0.209 s (0.208-0.214) | **0.118 s** (0.116-0.122) |
| max, median of 4 | 0.230 s | 0.131 s |
| first window (pipeline compilation) | 0.278 s | 0.246 s |
| mel + subsample + encoder (`encode_p50_s`) | 0.156 s | 0.068 s |
| WER / words | 31.59% / 1065 | 31.59% / 1065, transcript identical |

What is left: mel 9.5 ms on the CPU, the GPU subsample and encoder together
about 58 ms (`encode_p50_s` minus mel, inferred), and decode about 47 ms
(a per-stage profile with sequential timers, p50, taken before this change;
decode did not change). A window takes 108 joint steps and 77
prediction-network evaluations. Decode's Q8_0 GEMVs plateau from 4 threads
up, at about 40 GB/s of weights across threads; why is not established. 16
threads instead of 32 only takes decode to 39 ms, and capping the column
split's task count for one-row linears did not help (44-48 ms against 47 ms).

## LayerNorm and attention kernels on the GPU

Timing each encoder operation on its own at one 15 s window's shapes
(`parakeet_encoder_ops_timing_gpu`) showed LayerNorm and rel-pos attention
costing more than all the encoder's linears together. LayerNorm ran one thread
per row; attention ran one cube per query row, so every query re-read all of K
and P. LayerNorm now runs one 256-thread cube per row; attention runs as a
tiled scores kernel and a softmax-times-V kernel.

| op, per call at 188 rows | before | after | per window before | after |
|---|---|---|---|---|
| LayerNorm (120 per window) | 189 us | 27 us | 22.7 ms | 3.3 ms |
| rel-pos attention (24 per window) | 775 us | 155 us | 18.6 ms | 3.7 ms |
| all encoder ops, isolated (two idle runs each) | | | 67.8-68.7 ms | 30.5-30.8 ms |

Same 23 windows, the GPU-subsampler build and this one interleaved over four
rounds:

| 15 s window | before | after |
|---|---|---|
| end to end p50, median of 4 (range) | 0.118 s (0.114-0.120) | **0.089 s** (0.089-0.091) |
| max, median of 4 | 0.134 s | 0.103 s |
| mel + subsample + encoder (`encode_p50_s`) | 0.067 s | 0.042 s |
| WER / words | 31.59% / 1065 | 31.59% / 1065, transcript identical |

nemo-speech on CUDA does **0.046 s** p50 on these windows (WER 31.80%),
measured through its sidecar with the corrected harness described in
"Measuring nemo" below. This build is about 1.8x slower than that.

## CPU subsampler, channel-last

The CPU subsampler took about 81 ms per window, timed by stage: the two 1x1
convolutions sat between single-threaded transposes of 3M values each (pw1
27.5 ms), the first depthwise conv ran at about 1 GMAC/s (26.8 ms), and the
first conv was an im2col GEMM with K = 9 (11.6 ms). It now runs channel-last
like the device subsampler: the 1x1 convolutions are linears over
`[pixels][256]` with no transposes, and the strided convolutions loop taps
outermost and channels innermost, in output-row chunks on the pool. Stage
total about 22 ms.

Same 23 windows, CPU encoder, the previous build and this one interleaved over
six rounds. A background load of about 13% (indexer, antivirus, another
session's `cargo-sweep`) was running and could not be stopped; this build won
every round:

| 15 s window, CPU | before | after |
|---|---|---|
| end to end p50, median of 6 (range) | 0.651 s (0.624-0.676) | **0.612 s** (0.579-0.623) |
| max, median of 6 | 0.706 s | 0.644 s |
| mel + subsample + encoder (`encode_p50_s`) | 0.586 s | 0.540 s |
| WER / words | 31.59% / 1065 | 31.59% / 1065, transcript identical |

nemo-speech's CPU sidecar does 0.688 s p50 on these windows (WER 31.66%),
with the corrected harness below.

## Measuring nemo

The nemo figures come from its sidecar, driven by a small harness that sends
each window as one JSON request. The first version of the harness started its
timer before serializing the request in Python. That serialization (4.4 MB of
samples per window) costs 58-73 ms on its own, which nemo's real caller does
not pay, since it serializes natively. The harness now serializes before the
timer starts; the timer still covers writing the request, the sidecar's own
parse of it, inference, and reading the response. Three rounds on these 23
windows, transcripts byte-identical to the first version's:

| 15 s window, nemo-speech sidecar | first harness | corrected harness |
|---|---|---|
| CUDA p50 | 0.103 s | **0.046 s** (0.045-0.048) |
| CPU p50 | 0.688 s | **0.688 s** (0.678-0.718) |

The CPU figure did not move: the run-to-run spread on the CPU sidecar is as
wide as the serialization cost.

## Decode on the GPU

The greedy TDT loop now runs on the GPU when the encoder does
(`KernelBackend::place_transducer`). Each step is five kinds of kernel: LSTM
gates and cell per layer, the joint's prediction projection, the joint head,
and one control cube that takes the argmax, records the step, commits the
state on a non-blank, and advances time. The loop state lives on the device,
so the host only reads it between chunks of up to 32 steps, and the steps
once at the end. Weights are f32 (the Q8_0 values, dequantized once), and the
encoder projection runs on the device in f32, so the encoder output is never
read back.

A spike first timed one step at the real shapes: about 45-65 us queued, so
5-9 ms for a window's 108 steps, against 47 ms for decode on the CPU.

Same 23 windows; nemo through its sidecar (corrected harness), the previous
build and this one, interleaved over three rounds:

| 15 s window, GPU | nemo-speech | previous | this build |
|---|---|---|---|
| p50, per round | 0.046 / 0.046 / 0.046 s | 0.086 / 0.080 / 0.088 s | **0.045 / 0.043 / 0.044 s** |
| max, median of 3 | 0.052 s | 0.100 s | 0.048 s |
| first window, median of 3 | 0.284 s | 0.200 s | 0.305 s |
| WER / words | 31.80% / 1070 | 31.59% / 1065 | 31.59% / 1065, transcript identical |

The first window is slower than before: the decode kernels compile there.

## Mel by f64 FFT

The frontend spent about 10.5 ms of a 15 s window (timed by stage) in a direct
400-tap DFT per frame and a dense 128 x 257 mel projection; pre-emphasis,
padding and normalization together took 0.9 ms. It now uses a 512-point f64
radix-2 FFT and sums only each mel triangle's non-zero bins, staying in f64
(see the parity doc). Moving mel to the GPU would have saved about the same and
needed f32 accumulation there, since WGSL has no f64.

nemo through its sidecar (corrected harness), the previous build and this one,
interleaved over three rounds. Round 1 was disturbed by other load (nemo's CPU
p50 0.94 s, GPU 0.062 s); nemo's CPU figure has ranged 0.58-0.94 s across this
session's runs.

| 15 s window | nemo-speech | previous | this build |
|---|---|---|---|
| GPU p50, per round | 0.062 / 0.046 / 0.045 s | 0.048 / 0.044 / 0.043 s | **0.041 / 0.036 / 0.035 s** |
| GPU max, median of 3 | 0.049 s | 0.051 s | 0.039 s |
| CPU p50, per round | 0.943 / 0.880 / 0.581 s | 0.673 / 0.592 / 0.570 s | **0.558 / 0.562 / 0.541 s** |
| WER | 31.80% (GPU) / 31.66% (CPU) | 31.59% | 31.59%, transcripts identical |
