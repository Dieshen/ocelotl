# ggml Q8_0 x Q8_0 pin

Regenerates `fixtures/kernels/q8_0_x_q8_0_ggml_b11606.json`, the expected bits for
`Q8_0Activations::QuantizedQ8_0` (`crates/kernels/src/q8_0.rs`), from the official
llama.cpp b11606 CPU release itself, not from a reimplementation.

| step | command (Windows, MSVC developer prompt) |
|---|---|
| 1. verify the zip | SHA-256 of `llama-b11606-bin-win-cpu-x64.zip` must be `8c0f4f2a1b808eebe00e738edf027cceea1aa9e6c883618bd37151666093f1b4` |
| 2. extract | into a new empty folder, e.g. `cpu\` |
| 3. inputs | `python -I make_inputs.py input.bin` (default shape 256 in, 4 out, 3 rows) |
| 4. build | `cl /O2 ggml_q8_0_pin.c` and `cl /O2 /I <llama.cpp b11606>\ggml\include ggml_q8_0_mulmat.c` |
| 5. vec_dot | `ggml_q8_0_pin.exe cpu ggml-cpu-alderlake.dll input.bin out.bin` |
| 6. cross-check | `ggml_q8_0_mulmat.exe cpu ggml-cpu-alderlake.dll input.bin <threads> mm.bin`; its outputs must equal the tail of `out.bin` |
| 7. fixture | `python -I write_fixture.py input.bin out.bin ..\..\fixtures\kernels\q8_0_x_q8_0_ggml_b11606.json` |

`ggml_q8_0_pin` calls the DLL's own `quantize_row_q8_0` and `ggml_vec_dot_q8_0_q8_0`
through `ggml_get_type_traits_cpu`. `ggml_q8_0_mulmat` runs a real `ggml_mul_mat`
graph, which for Q8_0 x Q8_0 goes through llamafile's `tinyBLAS_Q0_AVX` in the
release build. Both give the same bits (recorded in the fixture's `mul_mat_crosscheck`).
