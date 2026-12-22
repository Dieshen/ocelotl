"""numpy models of ggml's two BF16 x BF16 paths on x86 AVX2, checked against the release."""
import numpy as np, struct, sys
f32 = np.float32
def bf16_rne(x):
    u = x.view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def widen(b): return (b.astype(np.uint32) << 16).view(np.float32)
def hsum8(v):
    p = (v[4:8] + v[0:4]).astype(f32)
    return f32(f32(p[0] + p[2]) + f32(p[1] + p[3]))
def tinyblas(w, x):  # one f32 accumulator lane per k % 8, exact products
    acc = np.zeros(8, dtype=f32)
    k = len(w) - len(w) % 8
    for blk in (w[:k] * x[:k]).astype(f32).reshape(-1, 8):
        acc = (acc + blk).astype(f32)
    rem = len(w) % 8
    if rem:  # load_partial zero-fills; the zero lanes still add 0*0
        tail = np.zeros(8, dtype=f32)
        tail[:rem] = (w[k:] * x[k:]).astype(f32)
        acc = (acc + tail).astype(f32)
    return hsum8(acc)
def vec_dot(w, x):  # four 8-lane accumulators over 32-wide steps, then a double tail
    n = len(w); m = n - n % 32
    c = np.zeros((4, 8), dtype=f32)
    for blk in (w[:m] * x[:m]).astype(f32).reshape(-1, 4, 8):
        c = (c + blk).astype(f32)
    c1 = ((c[0] + c[2]).astype(f32) + (c[1] + c[3]).astype(f32)).astype(f32)
    s = float(hsum8(c1))
    for i in range(m, n):
        s += float(f32(w[i] * x[i]))
    return f32(s)
ok = True
for tag in sys.argv[1:]:
    raw = open(f'bf-{tag}.bin', 'rb').read()
    n_in, n_out, n_act = struct.unpack('<3i', raw[:12])
    w = widen(np.frombuffer(raw[12:12 + 2 * n_in * n_out], dtype='<u2').reshape(n_out, n_in))
    x = np.frombuffer(raw[12 + 2 * n_in * n_out:], dtype='<f4').reshape(n_act, n_in)
    res = np.frombuffer(open(f'bfo-{tag}-alderlake-4.bin', 'rb').read()[2 * n_in * n_act:], dtype='<f4').reshape(n_act, n_out)
    xf = widen(bf16_rne(x.copy()))
    path = 'tinyblas' if (n_act >= 2 and n_out % 4 == 0) else 'vec_dot'
    fn = tinyblas if path == 'tinyblas' else vec_dot
    mine = np.array([[fn(w[o], xf[a]) for o in range(n_out)] for a in range(n_act)], dtype=f32)
    other = np.array([[(vec_dot if fn is tinyblas else tinyblas)(w[o], xf[a]) for o in range(n_out)] for a in range(n_act)], dtype=f32)
    eq = np.array_equal(mine.view(np.uint32), res.view(np.uint32))
    ok &= eq
    print(f'{tag:10s} expected path {path:8s}: model bits equal {eq}; the other path would differ in {int(np.sum(other.view(np.uint32) != res.view(np.uint32)))}/{res.size}')
print('ALL MATCH' if ok else 'MISMATCH')
