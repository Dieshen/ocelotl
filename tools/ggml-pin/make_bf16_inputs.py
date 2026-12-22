"""Deterministic BF16 weights and f32 activations for the ggml BF16 pin.

Row 0 starts with activations whose low 16 bits are exactly 0x8000 (a
round-to-nearest-even tie) on both an even and an odd upper half, plus
values just above and below the tie.
"""
import random, struct, sys
n_in, n_out, n_act = (int(v) for v in sys.argv[2:5])
rng = random.Random(20261218)
def f32_from_bits(u): return struct.unpack("<f", struct.pack("<I", u))[0]
w = [(0x3C00 + rng.randrange(0x0400)) | (0x8000 if rng.random() < 0.5 else 0) for _ in range(n_in * n_out)]
x = [rng.uniform(-8, 8) * 10 ** rng.uniform(-3, 1) for _ in range(n_in * n_act)]
ties = [0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000, 0x3F808001, 0x3F807FFF, 0x40490FDB, 0x00000000]
for i, u in enumerate(ties[: min(len(ties), n_in)]):
    x[i] = f32_from_bits(u)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<3i", n_in, n_out, n_act))
    f.write(struct.pack(f"<{len(w)}H", *w))
    f.write(struct.pack(f"<{len(x)}f", *x))
