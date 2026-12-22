# ggml pins

Regenerate the kernel fixtures in `fixtures/kernels/` from the official llama.cpp
b11606 CPU release itself, not from a reimplementation. Every program loads the
release DLLs directly and calls their own code.

Shared setup (Windows, MSVC developer prompt for building the pin programs):

| step | what |
|---|---|
| 1. verify the zip | SHA-256 of `llama-b11606-bin-win-cpu-x64.zip` must be `8c0f4f2a1b808eebe00e738edf027cceea1aa9e6c883618bd37151666093f1b4` |
| 2. extract | into a new empty folder, e.g. `cpu\` |
| 3. build | `cl /O2 /I <llama.cpp b11606>\ggml\include <program>.c` |

## Q8_0 x Q8_0 (`q8_0_x_q8_0_ggml_b11606.json`)

| step | command |
|---|---|
| inputs | `python -I make_inputs.py input.bin` (default 256 in, 4 out, 3 rows) |
| vec_dot | `ggml_q8_0_pin.exe cpu ggml-cpu-alderlake.dll input.bin out.bin` |
| cross-check | `ggml_q8_0_mulmat.exe cpu ggml-cpu-alderlake.dll input.bin <threads> mm.bin`; its outputs must equal the tail of `out.bin` |
| fixture | `python -I write_q8_0_fixture.py input.bin out.bin ..\..\fixtures\kernels\q8_0_x_q8_0_ggml_b11606.json` |

`ggml_q8_0_pin` calls the DLL's own `quantize_row_q8_0` and `ggml_vec_dot_q8_0_q8_0`.
`ggml_q8_0_mulmat` runs a real `ggml_mul_mat`, which for Q8_0 x Q8_0 goes through
llamafile's `tinyBLAS_Q0_AVX`. Both give the same bits.

## BF16 x BF16 (`bf16_x_bf16_ggml_b11606.json`)

| step | command |
|---|---|
| inputs | `python -I make_bf16_inputs.py bf-<shape>.bin <in> <out> <rows>` per shape |
| run | `ggml_bf16_pin.exe cpu ggml-cpu-alderlake.dll bf-<shape>.bin <threads> bfo-<shape>.bin` |
| model check | `python bf16_model.py <shape> ...` (needs numpy) must print `ALL MATCH` |
| fixture | `python -I write_bf16_fixture.py <fixture.json> bf-<shape>.bin bfo-<shape>.bin ...` |

`ggml_bf16_pin` applies the DLL's own BF16 `from_float` to the activations and runs a real
`ggml_mul_mat`. On AVX2 without AVX-512 that is llamafile `tinyBLAS<8>` when there are at
least 2 rows and the output count is a multiple of 4, and `ggml_vec_dot_bf16` otherwise.
`bf16_model.py` reproduces both orders. The committed fixture covers both paths, the
tinyBLAS partial last vector, and the vec_dot tail.

## NEOX RoPE (`rope_neox_ggml_b11606.json`)

| step | command |
|---|---|
| inputs | `python -I make_rope_inputs.py rope-swa.bin 256 1 10000 0` and `python -I make_rope_inputs.py rope-global.bin 512 1 1000000 1` |
| run | `ggml_rope_pin.exe cpu ggml-cpu-alderlake.dll rope-<tag>.bin <threads> ropeo-<tag>.bin` |
| fixture | `python -I write_rope_fixture.py <fixture.json> rope-swa.bin ropeo-swa.bin rope-global.bin ropeo-global.bin` |

`ggml_rope_pin` runs a real `ggml_rope_ext` graph with Gemma4's settings (NEOX, freq_scale 1,
ext_factor 0, attn_factor 1). Two facts the fixture pins: ggml builds each angle by repeated
multiplication (`theta *= theta_scale`), and the release, built by clang
(`cmake/x64-windows-llvm.cmake`), contracts each rotation line to a fused multiply-add. The
angles go through the Windows UCRT's `cosf`/`sinf`, so the bit-exact test runs only on
`x86_64-pc-windows-msvc`, whose `f32::cos`/`sin` gave the same bits.
