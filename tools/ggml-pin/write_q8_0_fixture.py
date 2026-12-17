"""Write fixtures/kernels/q8_0_x_q8_0_ggml_b11606.json from the pin outputs.

Usage: python -I write_q8_0_fixture.py <input.bin> <vec_dot output.bin> <fixture.json>
"""
import json
import struct
import sys

inp = open(sys.argv[1], "rb").read()
n_in, n_out, n_act = struct.unpack("<3i", inp[:12])
row_bytes = n_in // 32 * 34
weights = inp[12 : 12 + row_bytes * n_out]
x = inp[12 + row_bytes * n_out :]
out = open(sys.argv[2], "rb").read()
xq, res = out[: row_bytes * n_act], out[row_bytes * n_act :]
assert len(x) == 4 * n_in * n_act and len(res) == 4 * n_out * n_act
words = lambda b: [struct.unpack("<I", b[i : i + 4])[0] for i in range(0, len(b), 4)]
fixture = {
    "fixture_version": 1,
    "name": "q8_0_x_q8_0_ggml_b11606",
    "source": (
        "llama.cpp b11606 official CPU release (zip SHA-256 "
        "8c0f4f2a1b808eebe00e738edf027cceea1aa9e6c883618bd37151666093f1b4), "
        "ggml-cpu-alderlake.dll loaded directly: its own Q8_0 from_float "
        "(quantize_row_q8_0) and vec_dot (ggml_vec_dot_q8_0_q8_0), weights as the "
        "first operand. tools/ggml-pin regenerates it."
    ),
    "mul_mat_crosscheck": (
        "ggml_mul_mat through the same release DLLs (which runs the llamafile "
        "tinyBLAS_Q0_AVX kernel for Q8_0 x Q8_0) gave bit-identical outputs to "
        "vec_dot on 5 shapes (in x out x act: 256x4x3, 256x9x7, 256x9x1, "
        "1024x13x6, 2560x17x11) at 1 and 4 threads; ggml-cpu-haswell.dll gave the "
        "same bits as alderlake"
    ),
    "input_features": n_in,
    "output_features": n_out,
    "activation_rows": n_act,
    "edge_cases": (
        "activation row 0 block 0 is all zeros (amax = 0); row 1 block 0 has amax "
        "127, so id = 1 and 2.5, -3.5, 0.5, -0.5, 1.5, -2.5, 3.5 are exact rounding ties"
    ),
    "weights_hex": weights.hex(),
    "activations_f32_bits": words(x),
    "expected_quantized_activations_hex": [
        xq[a * row_bytes : (a + 1) * row_bytes].hex() for a in range(n_act)
    ],
    "expected_outputs_f32_bits": words(res),
}
with open(sys.argv[3], "w") as f:
    json.dump(fixture, f, indent=1)
