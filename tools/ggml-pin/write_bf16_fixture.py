"""Write fixtures/kernels/bf16_x_bf16_ggml_b11606.json from BF16 pin runs.

Usage: python -I write_bf16_fixture.py <fixture.json> <input.bin> <output.bin> [<input.bin> <output.bin> ...]
Each output.bin comes from ggml_bf16_pin.exe on the matching input.bin.
"""
import json, struct, sys

cases = []
for inp_path, out_path in zip(sys.argv[2::2], sys.argv[3::2]):
    inp = open(inp_path, "rb").read()
    n_in, n_out, n_act = struct.unpack("<3i", inp[:12])
    w = inp[12 : 12 + 2 * n_in * n_out]
    x = inp[12 + 2 * n_in * n_out :]
    out = open(out_path, "rb").read()
    xb, res = out[: 2 * n_in * n_act], out[2 * n_in * n_act :]
    assert len(x) == 4 * n_in * n_act and len(res) == 4 * n_out * n_act
    cases.append({
        "input_features": n_in,
        "output_features": n_out,
        "rows": n_act,
        "ggml_path": "tinyblas" if n_act >= 2 and n_out % 4 == 0 else "vec_dot",
        "weights_bf16": list(struct.unpack(f"<{n_in * n_out}H", w)),
        "activations_f32_bits": list(struct.unpack(f"<{n_in * n_act}I", x)),
        "expected_activations_bf16": list(struct.unpack(f"<{n_in * n_act}H", xb)),
        "expected_outputs_f32_bits": list(struct.unpack(f"<{n_out * n_act}I", res)),
    })
fixture = {
    "fixture_version": 1,
    "name": "bf16_x_bf16_ggml_b11606",
    "source": (
        "llama.cpp b11606 official CPU release (zip SHA-256 "
        "8c0f4f2a1b808eebe00e738edf027cceea1aa9e6c883618bd37151666093f1b4), "
        "ggml-cpu-alderlake.dll loaded directly: its BF16 from_float on the "
        "activations and a real ggml_mul_mat graph with BF16 weights. "
        "ggml-cpu-haswell.dll and 1 or 4 threads give the same bits. "
        "tools/ggml-pin regenerates it."
    ),
    "paths": (
        "x86 AVX2 without AVX-512: llamafile tinyBLAS<8> when rows >= 2 and "
        "output_features % 4 == 0, else ggml_vec_dot_bf16"
    ),
    "edge_cases": (
        "the first activations of each case sit on or next to a bf16 rounding tie "
        "(low 16 bits 0x8000 with even and odd upper halves); input_features 40 "
        "leaves a vec_dot tail past the last 32-wide step; input_features 12, 20 and 36 "
        "leave a tinyBLAS partial last vector"
    ),
    "cases": cases,
}
with open(sys.argv[1], "w") as f:
    json.dump(fixture, f, separators=(",", ":"))
