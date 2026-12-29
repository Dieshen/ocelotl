"""Expected values for Sortformer's encoder, from NVIDIA's own code.

Runs NeMo's `TransformerEncoder`, unmodified, in f32 on the CPU, and works out how far
another right implementation may be from it.

    python -I generate_encoder.py REFERENCE_DIR
        A tiny encoder with random weights. Writes encoder.json, encoder.f32 and encoder.i8.
    python -I generate_encoder.py REFERENCE_DIR MODEL.gguf OUT_DIR RECORDING.wav [seconds]
        The released model, its Q8_0 weights widened to f32, on a recording. For the opt-in
        test. Large, and derived from the model's weights: not for the repository.

README.md says what goes in REFERENCE_DIR. Not run by any test or by CI.
"""

import hashlib
import json
import math
import pathlib
import struct
import sys
import types
import wave

import numpy as np
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
SHA256 = {
    "features.py": "456702961c4c280a020daf2a5ded889a2d3efd4f2c35184b4455dd0c6142f3c1",
    "transformer_encoder.py": "e7dd9f567752ead02a6617e796c5a9880ca6e22683a7c9bb07fb4b6fd5dd3526",
    "transformer_encoder_utils.py": "ebb835be56f1f3d9152dc25fa0411a9b4aa69a0bb8b72cdb42ad5ea18812423f",
    "multi_head_attention.py": "47bb2f9e8dad9041e470f3730053ed5b493a32e01d0ed5fd621fe7f857e2ee2d",
    "subsampling.py": "63e37e3eaabed4a96700e93611a177139e97aad99da3f242caa37a33afff9839",
}


def forbid_side_effects(allowed):
    """Fail on any network or process use, and on writes to any other file."""

    def hook(event, args):
        if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.system", "os.startfile", "winreg.")):
            raise RuntimeError(f"reference code tried {event}")
        if event == "open" and isinstance(args[1], str) and set(args[1]) & set("wax+"):
            if not isinstance(args[0], str | pathlib.Path) or pathlib.Path(args[0]).resolve() not in allowed:
                raise RuntimeError(f"reference code tried to write {args[0]}")

    sys.addaudithook(hook)


def module(name, package=False, **contents):
    m = types.ModuleType(name)
    if package:
        m.__path__ = []
    m.__dict__.update(contents)
    sys.modules[name] = m
    parent, _, child = name.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], child, m)
    return m


def unused(*_, **__):
    raise RuntimeError("not part of this reference")


def run_audited(folder, file, name):
    source = (folder / file).read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256[file]:
        raise SystemExit(f"{file} is not the audited file")
    space = module(name)
    exec(compile(source, file, "exec"), space.__dict__)
    return space


def load_nemo(folder):
    """NeMo's files on stand-ins for what they import and these paths do not call."""
    for name in ("nemo", "nemo.core", "nemo.core.classes", "nemo.core.utils", "nemo.collections", "nemo.collections.asr",
                 "nemo.collections.asr.models", "nemo.collections.asr.modules", "nemo.collections.asr.modules.transformer",
                 "nemo.collections.asr.parts", "nemo.collections.asr.parts.mixins", "nemo.collections.asr.parts.submodules",
                 "nemo.collections.asr.parts.preprocessing", "nemo.collections.common", "nemo.collections.common.parts"):
        module(name, package=True)
    nothing = type("NotUsedHere", (), {})
    quiet = types.SimpleNamespace(info=lambda *_, **__: None, debug=lambda *_, **__: None, warning=print)
    module("nemo.utils", package=True, logging=quiet, avoid_float16_autocast_context=unused)
    module("nemo.utils.decorators", experimental=lambda c: c)
    module("nemo.core.classes.module", NeuralModule=type("NeuralModule", (nn.Module,), {}), freeze=unused, unfreeze=unused)
    module("nemo.core.classes.exportable", Exportable=type("Exportable", (), {}))
    module("nemo.core.neural_types", AcousticEncodedRepresentation=nothing, LengthsType=nothing, NeuralType=nothing,
           SpectrogramType=nothing)
    module("nemo.core.utils.optional_libs", TRITON_AVAILABLE=False, triton_required=lambda f: f)
    module("nemo.collections.asr.parts.packed_sequence", PackedEncoderActivations=nothing, PackedSlotLayout=nothing,
           lengths_to_cu_seqlens=unused, packed_slot_layout=unused, pack_encoder_output=unused,
           packed_encoder_position_ids=unused, _new_packed_encoder_activations=unused)
    module("nemo.collections.asr.parts.submodules.packed_attention", PackedAttentionContext=nothing, packed_attention=unused)
    module("nemo.collections.asr.parts.submodules.causal_convs", CausalConv1D=nn.Module, CausalConv2D=nn.Module)
    module("nemo.collections.asr.models.configs", CacheAwareStreamingConfig=nothing)
    module("nemo.collections.asr.modules.transformer.transformer_modules", GatedPositionWiseFF=nn.Module)
    module("nemo.collections.asr.parts.mixins.language_conditioning", LanguageConditioningMixin=type("A", (), {}))
    module("nemo.collections.asr.parts.mixins.streaming", StreamingEncoder=type("B", (), {}))
    module("nemo.collections.asr.parts.preprocessing.perturb", AudioAugmentor=nothing)
    module("nemo.collections.asr.parts.preprocessing.segment", AudioSegment=nothing)
    module("nemo.collections.common.parts.utils", build_module=unused)
    module("librosa", filters=types.SimpleNamespace(mel=lambda **_: [[0.0] * 257] * 128))

    run_audited(folder, "multi_head_attention.py", "nemo.collections.asr.parts.submodules.multi_head_attention")
    run_audited(folder, "subsampling.py", "nemo.collections.asr.parts.submodules.subsampling")
    run_audited(folder, "transformer_encoder_utils.py", "nemo.collections.asr.modules.transformer_encoder_utils")
    encoder = run_audited(folder, "transformer_encoder.py", "nemo.collections.asr.modules.transformer_encoder")
    features = run_audited(folder, "features.py", "nemo.collections.asr.parts.preprocessing.features")
    return encoder.TransformerEncoder, features.FilterbankFeatures


class Gguf:
    """Every tensor of a GGUF as f32, in PyTorch's order of dimensions."""

    SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, path):
        self.data, self.at = path.read_bytes(), 4
        assert self.data[:4] == b"GGUF" and self.read("I") == 3
        tensors, pairs = self.read("Q"), self.read("Q")
        self.meta = {}
        for _ in range(pairs):
            key = self.text()
            self.meta[key] = self.value(self.read("I"))
        self.table = {}
        for _ in range(tensors):
            name = self.text()
            shape = [self.read("Q") for _ in range(self.read("I"))]
            self.table[name] = (shape[::-1], self.read("I"), self.read("Q"))
        align = self.meta.get("general.alignment", 32)
        self.start = (self.at + align - 1) // align * align

    def read(self, kind):
        (value,) = struct.unpack_from("<" + kind, self.data, self.at)
        self.at += struct.calcsize("<" + kind)
        return value

    def text(self):
        size = self.read("Q")
        self.at += size
        return self.data[self.at - size : self.at].decode()

    def value(self, kind):
        if kind == 8:
            return self.text()
        if kind == 9:
            item = self.read("I")
            return [self.value(item) for _ in range(self.read("Q"))]
        return self.read(self.SCALARS[kind])

    def tensor(self, name):
        shape, kind, offset = self.table[name]
        count, at = int(np.prod(shape)), self.start + offset
        if kind == 0:
            flat = np.frombuffer(self.data, "<f4", count, at)
        elif kind == 1:
            flat = np.frombuffer(self.data, "<f2", count, at)
        elif kind == 8:  # Q8_0: an f16 scale and 32 signed bytes
            blocks = np.frombuffer(self.data, np.dtype([("scale", "<f2"), ("q", "i1", 32)]), count // 32, at)
            flat = blocks["scale"].astype(np.float32)[:, None] * blocks["q"].astype(np.float32)
        else:
            raise SystemExit(f"{name}: type {kind}")
        return torch.from_numpy(flat.astype(np.float32).reshape(shape).copy())


# How far apart two right answers may lie.
#
# Written before ocelotl's encoder was, and computed from NeMo's values and the weights only.
# Each stage is run again in f64, and every operation is disturbed by as much as f32 could
# round it, with a random sign. How far the result moves is what rounding can do to it. `U`
# is the unit roundoff of f32.
#
# - A sum of n products is off by up to sqrt(n) U of the sum of their absolute values: n
#   roundings of independent sign. The strict bound has n in place of sqrt(n).
# - The limit is the furthest any row moves in DRAWS runs, as a part of the row, twice: both
#   sides round.
#
# Where a CPU has VNNI, ocelotl also rounds the inputs of Q8_0 layers to 8 bits. That is held to
# a reference that rounds them too: the same f64 stages with `round8` and nothing disturbed. Its
# limits come from the same runs with `round8` added, which also lets values near the edge of a
# step fall to either side. How far the rounding moves NeMo's values is not part of any limit.
#
# One value that falls to the other side moves its row thousands of times further than f32 does.
# The furthest row is therefore a coarse measure of the rounded path, and there is a second
# limit on the middle row. In the tiny encoder most rows meet no such value, so it is a fine one.
#
# Multiplying the largest gain of each matrix instead is stricter in form and says nothing:
# it allows block 1 an error as large as its result.

U = 2.0**-24
DRAWS = 16
# `ocelotl_kernels::activation::GELU_ERF_MAX_ERROR`.
GELU_ERROR = 6e-7


class Exact:
    def __init__(self, eight=False):
        self.eight = eight

    def off(self, y, by):
        return y


class Rounded:
    """Disturbs every operation."""

    def __init__(self, seed, eight):
        self.random, self.eight = np.random.Generator(np.random.PCG64(seed)), eight

    def off(self, y, by):
        return y + by * self.random.choice([-1.0, 1.0], y.shape)


def round8(x):
    """ggml's Q8_0: a scale for each 32 values, kept in f16. Computed in f32, as ggml and ocelotl
    do, because that decides values near the edge of a step. Halves go to the even neighbour."""
    blocks = x.astype(np.float32).reshape(-1, 32)
    top = np.abs(blocks).max(1, keepdims=True)
    most = np.float32(127.0)
    q = np.rint(blocks * np.divide(most, top, out=np.zeros_like(top), where=top != 0))
    return (q.astype(np.float64) * (top / most).astype(np.float16)).reshape(x.shape)


def linear(f, x, w, b=0.0):
    x = round8(x) if f.eight else x
    return f.off(x @ w.T + b, math.sqrt(w.shape[1]) * U * (np.abs(x) @ np.abs(w).T + np.abs(b)))


def layer_norm(f, x, w, b):
    several = math.sqrt(x.shape[-1]) * U
    mean = x.mean(-1, keepdims=True)
    mean = f.off(mean, several * np.abs(x).mean(-1, keepdims=True))
    variance = ((x - mean) ** 2).mean(-1, keepdims=True) + 1e-5
    z = (x - mean) / np.sqrt(f.off(variance, several * variance))
    y = f.off(z, 4 * U * np.abs(z)) * w + b
    return f.off(y, U * (np.abs(y - b) + np.abs(y)))


def rotate(f, x, base=10_000.0):
    """Position i turns pair p by i * base^(-2p/n). That frequency and angle take 4 roundings."""
    rows, n = x.shape
    pair = np.arange(n // 2)
    # The frequency is worked out once, so its error is the same in every row.
    angle = np.arange(rows)[:, None] * f.off(base ** (-2.0 * pair / n), 4 * U * base ** (-2.0 * pair / n))
    a, b = x[:, : n // 2], x[:, n // 2 :]
    y = np.concatenate([a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)], -1)
    return f.off(y, 3 * U * np.tile(np.abs(a) + np.abs(b), 2))


def attention(f, q, k, v):
    rows, n = q.shape
    scale = 1.0 / math.sqrt(n)
    scores = q @ k.T * scale
    scores = f.off(scores, (math.sqrt(n) + 2) * U * scale * (np.abs(q) @ np.abs(k).T))
    p = np.exp(scores - scores.max(-1, keepdims=True))
    # exp is good to a few units in the last place, taken as 8 U.
    p = f.off(p, 8 * U * p)
    p /= p.sum(-1, keepdims=True)
    return f.off(p @ v, 2 * math.sqrt(rows) * U * (p @ np.abs(v)))


def block(f, x, w, name, heads):
    w = {n.removeprefix(name + "."): value for n, value in w.items() if n.startswith(name + ".")}
    width = x.shape[1]
    qkv = linear(f, layer_norm(f, x, w["norm1.weight"], w["norm1.bias"]), w["attn.w_qkv.weight"])
    q, k, v = (np.split(part, heads, -1) for part in np.split(qkv, 3, -1))
    heard = [attention(f, rotate(f, q[h]), rotate(f, k[h]), v[h]) for h in range(heads)]
    x = x + linear(f, np.concatenate(heard, -1), w["attn.out_proj.weight"], w["attn.out_proj.bias"])
    x = f.off(x, U * np.abs(x))
    y = linear(f, layer_norm(f, x, w["norm2.weight"], w["norm2.bias"]), w["ffn.net.0.weight"], w["ffn.net.0.bias"])
    y = f.off(torch.nn.functional.gelu(torch.from_numpy(y)).numpy(), GELU_ERROR)
    x = x + linear(f, y, w["ffn.net.3.weight"], w["ffn.net.3.bias"])
    assert x.shape[1] == width
    return f.off(x, U * np.abs(x))


def distance(got, want):
    """How far the furthest row of `got` and the middle one are from `want`, as parts of the row."""
    rows = np.sort(np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1))
    return float(rows[-1]), float(rows[len(rows) // 2])


def limit(runs, reference):
    furthest, middle = zip(*(distance(run, reference) for run in runs))
    return {"furthest": 2 * max(furthest), "middle": 2 * max(middle)}


def disturbed(stage, eight=False):
    return [stage(Rounded(seed, eight)) for seed in range(DRAWS)]


def limits_of(stages, w, heads, blocks):
    """The limits, and the stages of the reference that rounds its inputs to 8 bits."""
    x = {name: value.astype(np.float64) for name, value in stages.items()}
    w = {name: value.numpy().astype(np.float64) for name, value in w.items()}
    names = [f"block_{i:02}_in" for i in range(blocks + 1)]

    def join(f):
        return linear(f, x["stacked"], w["pre_encode.proj.weight"])

    def first(f):
        return layer_norm(f, x["joined"], w["embed_norm.weight"], w["embed_norm.bias"])

    def last(f, x=x[names[-1]]):
        return layer_norm(f, x, w["final_norm.weight"], w["final_norm.bias"])

    def alone(i):
        return lambda f: block(f, x[names[i]], w, f"layers.{i}", heads)

    def chain(f):
        """Every block in a row, then the last norm."""
        at, all_of_them = x[names[0]], []
        for i in range(blocks):
            at = block(f, at, w, f"layers.{i}", heads)
            all_of_them.append(at)
        return [*all_of_them, last(f, at)]

    def in_f32(stage, nemo):
        exact = stage(Exact())
        # The stages above are NeMo's, or their limits would be of something else.
        assert distance(nemo, exact)[0] < 1e-4
        return limit(disturbed(stage), exact)["furthest"]

    f32 = {
        "joined": in_f32(join, x["joined"]),
        "block_00_in": in_f32(first, x[names[0]]),
        "blocks": [in_f32(alone(i), x[names[i + 1]]) for i in range(blocks)],
        "encoded": in_f32(last, x["encoded"]),
    }
    rounded = {"rounded_joined": join(Exact(True))}
    rounded |= {f"rounded_block_{i + 1:02}": alone(i)(Exact(True)) for i in range(blocks)}
    in_a_row = chain(Exact(True))
    rounded |= {f"rounded_chain_{i + 1:02}": value for i, value in enumerate(in_a_row)}
    runs = disturbed(chain, True)
    eight_bit = {
        "joined": limit(disturbed(join, True), rounded["rounded_joined"]),
        "blocks": [limit(disturbed(alone(i), True), rounded[f"rounded_block_{i + 1:02}"]) for i in range(blocks)],
        # Block n of the chain at n - 1, and the last norm after them.
        "chain": [limit([run[i] for run in runs], in_a_row[i]) for i in range(blocks + 1)],
    }
    return {"f32": f32, "eight_bit": eight_bit}, {name: value.astype(np.float32) for name, value in rounded.items()}


def run(encoder, mel, blocks):
    """Every stage of NeMo's encoder on `mel`, `[frame][band]`, as `[row][value]`."""
    stages = {}

    def keep(name, t):
        stages[name] = t.detach()[0].contiguous().numpy().copy()

    encoder.pre_encode.proj.register_forward_pre_hook(lambda _m, i: keep("stacked", i[0]))
    encoder.pre_encode.proj.register_forward_hook(lambda _m, _i, o: keep("joined", o))
    encoder.embed_norm.register_forward_hook(lambda _m, _i, o: keep("block_00_in", o))
    for i, layer in enumerate(encoder.layers):
        layer.attn.register_forward_hook(lambda _m, _i, o, i=i: keep(f"block_{i:02}_attention", o))
        # The input of a block is the output of the one before.
        layer.register_forward_hook(lambda _m, _i, o, i=i: keep(f"block_{i + 1:02}_in", o))
    encoded, _ = encoder(mel.T[None], torch.tensor([len(mel)]))
    keep("encoded", encoded.transpose(1, 2))
    assert len(stages) == 4 + 2 * blocks
    return stages


ABOUT = {"nemo": "NVIDIA-NeMo/NeMo 3d4a2ceb8bd8adf81e7ab6ba615f28d188636c73", "torch": torch.__version__}
SAME = {"subsampling": "feature_stacking", "subsampling_factor": 8, "self_attention_model": "rope", "pos_emb_max_len": 5000,
        "xscaling": False, "qkv_bias": False, "qk_norm": False, "pre_block_norm": True, "attn_mode": "full"}


def tiny(TransformerEncoder):
    bands, width, heads, blocks, frames = 4, 32, 2, 2, 53
    encoder = TransformerEncoder(feat_in=bands, feat_out=-1, n_layers=blocks, d_model=width, n_heads=heads, ff_expansion=2.0,
                                 **SAME).eval()
    # Whole numbers times a power of two, so that they are the same in f32 and in Q8_0.
    random = np.random.Generator(np.random.PCG64(20261228))
    state, table, raw = {}, [], b""
    for name, value in encoder.state_dict().items():
        norm = "norm" in name and name.endswith(".weight")
        whole = random.integers(32, 128, value.shape) if norm else random.integers(-127, 128, value.shape)
        shift = 6 if norm else 8 if "w_qkv" in name else 9
        state[name] = torch.from_numpy((whole / 2.0**shift).astype(np.float32))
        table.append({"name": name, "shape": list(value.shape), "shift": shift})
        raw += whole.astype(np.int8).tobytes()
    encoder.load_state_dict(state, strict=True)
    mel = (random.integers(-512, 512, (frames, bands)) / 128.0).astype(np.float32)
    stages = {"mel": mel, **run(encoder, torch.from_numpy(mel), blocks)}
    about = {**ABOUT, "encoder.i8": "the weights, one signed byte each and times 2^-shift, in the order of `weights`",
             "encoder.f32": "little-endian f32, `[row][value]`, in the order of `stages`"}
    limits, rounded = limits_of(stages, state, heads, blocks)
    return {"about": about, "heads": heads, "weights": table}, stages | rounded, limits, raw


def real(TransformerEncoder, FilterbankFeatures, gguf, recording, seconds):
    with wave.open(recording) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16_000, 1, 2)
        samples = min(w.getnframes(), int(seconds * 16_000))
        audio = np.frombuffer(w.readframes(samples), "<i2").astype(np.float32) / 32_768.0
    # The released model_config.yaml.
    features = FilterbankFeatures(sample_rate=16_000, n_window_size=400, n_window_stride=160, window="hann", normalize="NA",
                                  n_fft=512, nfilt=128, dither=1e-5, frame_splicing=1, pad_to=16).eval()
    features.fb.copy_(gguf.tensor("preprocessor.fb")[None])
    mel, frames = features(torch.from_numpy(audio.copy())[None], torch.tensor([samples]))
    mel = mel[0, :, : int(frames[0])].T.contiguous()
    blocks, heads = 31, 8
    encoder = TransformerEncoder(feat_in=128, feat_out=-1, n_layers=blocks, d_model=512, n_heads=heads, ff_expansion=4.0, **SAME)
    state = {n.removeprefix("encoder."): gguf.tensor(n) for n in gguf.table if n.startswith("encoder.")}
    encoder.eval().load_state_dict(state, strict=True)
    stages = {"mel": mel.numpy(), **run(encoder, mel, blocks)}
    limits, rounded = limits_of(stages, state, heads, blocks)
    return {"about": ABOUT, "heads": heads}, stages | rounded, limits


def main():
    folder = pathlib.Path(sys.argv[1])
    out = HERE if len(sys.argv) == 2 else pathlib.Path(sys.argv[3]).resolve()
    files = [out / f"encoder.{kind}" for kind in ("json", "f32", "i8")]
    TransformerEncoder, FilterbankFeatures = load_nemo(folder)
    if len(sys.argv) == 2:
        forbid_side_effects(files)
        manifest, stages, limits, raw = tiny(TransformerEncoder)
        files[2].write_bytes(raw)
    else:
        gguf = Gguf(pathlib.Path(sys.argv[2]))
        out.mkdir(parents=True, exist_ok=True)
        forbid_side_effects(files)
        seconds = float(sys.argv[5]) if len(sys.argv) > 5 else math.inf
        manifest, stages, limits = real(TransformerEncoder, FilterbankFeatures, gguf, sys.argv[4], min(seconds, 1e6))
    manifest["stages"] = [{"name": name, "shape": list(value.shape)} for name, value in stages.items()]
    manifest["limits"] = limits
    files[0].write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    files[1].write_bytes(b"".join(value.astype("<f4").tobytes() for value in stages.values()))
    print({name: list(value.shape) for name, value in list(stages.items())[:4]})
    for kind, of in limits.items():
        for name, value in of.items():
            each = value if isinstance(value, list) else [value]
            for row in ("furthest", "middle") if kind == "eight_bit" else ("furthest",):
                print(kind, name, row, " ".join(f"{v[row] if isinstance(v, dict) else v:.1e}" for v in each))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    torch.use_deterministic_algorithms(True)  # imports much of PyTorch, so before the guard
    torch.set_num_threads(1)
    with torch.no_grad():
        main()
