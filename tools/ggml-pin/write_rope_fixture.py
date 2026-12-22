"""Write fixtures/kernels/rope_neox_ggml_b11606.json from RoPE pin runs.

Usage: python -I write_rope_fixture.py <fixture.json> <input.bin> <output.bin> [...]
"""
import json, struct, sys

cases = []
for inp_path, out_path in zip(sys.argv[2::2], sys.argv[3::2]):
    raw = open(inp_path, "rb").read()
    hd, nh, nt, has_ff = struct.unpack("<4i", raw[:16])
    (base,) = struct.unpack("<f", raw[16:20])
    off = 20
    ff = None
    if has_ff:
        ff = list(struct.unpack(f"<{hd // 2}I", raw[off : off + 2 * hd])); off += 2 * hd
    pos = list(struct.unpack(f"<{nt}i", raw[off : off + 4 * nt])); off += 4 * nt
    n = hd * nh * nt
    x = list(struct.unpack(f"<{n}I", raw[off : off + 4 * n]))
    y = list(struct.unpack(f"<{n}I", open(out_path, "rb").read()))
    cases.append({"head_dim": hd, "n_head": nh, "positions": pos, "freq_base_f32_bits": struct.unpack("<I", struct.pack("<f", base))[0],
                  "freq_factors_f32_bits": ff, "x_f32_bits": x, "expected_f32_bits": y})
fixture = {
    "fixture_version": 1,
    "name": "rope_neox_ggml_b11606",
    "source": (
        "llama.cpp b11606 official CPU release (zip SHA-256 "
        "8c0f4f2a1b808eebe00e738edf027cceea1aa9e6c883618bd37151666093f1b4): a real "
        "ggml_rope_ext graph (GGML_ROPE_TYPE_NEOX, n_dims = head_dim, freq_scale 1, "
        "ext_factor 0, attn_factor 1) on ggml-cpu-alderlake.dll; haswell and 1 or 4 "
        "threads give the same bits. tools/ggml-pin regenerates it."
    ),
    "layout": "x and expected are [position][head][head_dim]",
    "cases": cases,
}
with open(sys.argv[1], "w") as f:
    json.dump(fixture, f, separators=(",", ":"))
