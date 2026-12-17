"""Deterministic Q8_0 weights and f32 activations for the ggml pin.

Activation row 0 block 0 is all zeros (the amax = 0 branch). Row 1 block 0 has
amax exactly 127, so id = 1 and the values 2.5, -3.5, 0.5 sit exactly on
rounding ties (nearest-even and half-away-from-zero disagree there).
"""

import random
import struct
import sys

n_in, n_out, n_act = (int(v) for v in (sys.argv[2:5] if len(sys.argv) > 2 else (256, 4, 3)))
rng = random.Random(20261217)


def f16_bits(v):
    return struct.unpack("<H", struct.pack("<e", v))[0]


w = bytearray()
for _ in range(n_out * n_in // 32):
    w += struct.pack("<H", f16_bits(rng.uniform(0.002, 0.05)))
    w += bytes(rng.randrange(256) for _ in range(32))

x = [
    [rng.uniform(-6.0, 6.0) * (10 ** rng.uniform(-2, 1)) for _ in range(n_in)]
    for _ in range(n_act)
]
x[0][0:32] = [0.0] * 32
ties = [127.0, 2.5, -3.5, 0.5, -0.5, 1.5, -2.5, 3.5] + [
    rng.uniform(-100, 100) for _ in range(24)
]
x[1 if n_act > 1 else 0][32 if n_act == 1 else 0 : 64 if n_act == 1 else 32] = ties

with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<3i", n_in, n_out, n_act))
    f.write(bytes(w))
    for row in x:
        f.write(struct.pack(f"<{n_in}f", *row))
print("wrote", sys.argv[1])
