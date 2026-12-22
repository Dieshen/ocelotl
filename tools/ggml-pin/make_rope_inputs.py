"""Inputs for the RoPE pin: deterministic activations at chosen positions."""
import random, struct, sys
head_dim, n_head, base, use_ff = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
positions = [0, 1, 7, 100, 511, 1023, 4097, 32767]
rng = random.Random(1217 + head_dim)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<4if", head_dim, n_head, len(positions), use_ff, base))
    if use_ff:
        # Proportional RoPE: rotate the first quarter, freeze the rest.
        ff = [1.0 if i < head_dim // 8 else 1.0e30 for i in range(head_dim // 2)]
        f.write(struct.pack(f"<{len(ff)}f", *ff))
    f.write(struct.pack(f"<{len(positions)}i", *positions))
    n = head_dim * n_head * len(positions)
    f.write(struct.pack(f"<{n}f", *[rng.uniform(-3, 3) for _ in range(n)]))
