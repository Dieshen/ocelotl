"""Expected values for what turns Sortformer's encoder rows into speakers, from NVIDIA's own code.

Runs NeMo's `SortformerModules`, unmodified, in f32 on the CPU. The limits are found as in
generate_encoder.py, whose helpers this uses.

    python -I generate_head.py REFERENCE_DIR
        A tiny head with random weights. Writes head.json, head.f32 and head.i8.
    python -I generate_head.py REFERENCE_DIR MODEL.gguf OUT_DIR RECORDING.wav
        The released model on a recording, encoder included. For the opt-in test. Takes a few
        minutes for 11 s. Derived from the model's weights: not for the repository.

README.md says what goes in REFERENCE_DIR. Not run by any test or by CI.
"""

import importlib.util
import json
import math
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("generate_encoder", HERE / "generate_encoder.py")
sys.dont_write_bytecode = True
net = importlib.util.module_from_spec(spec)
spec.loader.exec_module(net)
net.SHA256["sortformer_modules.py"] = "7765bb73e31adf73b98931d512f87c2fdf8e3067de44560213fd063e5780e04a"
U = net.U
FACTOR = 8


def in_f32(f, x, w, b):
    """A linear layer whose weights are not in Q8_0, so its inputs are never rounded to 8 bits."""
    eight, f.eight = f.eight, False
    y = net.linear(f, x, w, b)
    f.eight = eight
    return y


def project(f, x, w):
    return net.linear(f, x, w["encoder_proj.weight"], w["encoder_proj.bias"])


def upsample(f, x, w):
    """The convolution as a linear layer over three rows, zeros past both ends."""
    padded = np.pad(x, ((1, 1), (0, 0)))
    three = np.concatenate([padded[:-2], padded[1:-1], padded[2:]], -1)
    kernel = w["subpixel_upsample.weight"].transpose(0, 2, 1).reshape(-1, three.shape[1])
    return in_f32(f, three, kernel, w["subpixel_upsample.bias"]).reshape(-1, x.shape[1])


def logits_of(f, x, w):
    x = in_f32(f, np.maximum(x, 0), w["first_hidden_to_hidden.weight"], w["first_hidden_to_hidden.bias"])
    return in_f32(f, np.maximum(x, 0), w["single_hidden_to_spks.weight"], w["single_hidden_to_spks.bias"])


def sigmoid(f, x):
    p = 1 / (1 + np.exp(-x))
    # exp is good to a few units in the last place, taken as 8 U.
    return f.off(p, 8 * U * p)


def average(f, p):
    p = p.reshape(-1, FACTOR, p.shape[1]).mean(1)
    return f.off(p, (math.sqrt(FACTOR) + 1) * U * p)


def head(f, x, w):
    return sigmoid(f, logits_of(f, upsample(f, project(f, x, w), w), w))


def apart(got, want):
    """For probabilities: the largest difference and the mean one."""
    off = np.abs(got - want)
    return float(off.max()), float(off.mean())


def limit(runs, reference):
    most, mean = zip(*(apart(run, reference) for run in runs))
    return {"max": 2 * max(most), "mean": 2 * max(mean)}


def limits_of(stages, w, encoder=None):
    """The limits, and the stages of the reference that rounds its inputs to 8 bits. `encoder` is
    (weights, blocks, heads), for the network from the joined rows on."""
    x = {name: value.astype(np.float64) for name, value in stages.items()}
    w = {name: value.numpy().astype(np.float64) for name, value in w.items()}

    def rows(stage, nemo):
        exact = stage(net.Exact())
        assert net.distance(nemo, exact)[0] < 1e-4
        return net.limit(net.disturbed(stage), exact)["furthest"]

    def near(stage, nemo):
        exact = stage(net.Exact())
        assert apart(nemo, exact)[0] < 1e-4
        return limit(net.disturbed(stage), exact)

    def first(f):
        return project(f, x["encoded"], w)

    def whole(f):
        return head(f, x["encoded"], w)

    rounded = {"rounded_projected": first(net.Exact(True)), "rounded_probabilities": whole(net.Exact(True))}
    limits = {
        "f32": {
            "projected": rows(first, x["projected"]),
            "upsampled": rows(lambda f: upsample(f, x["projected"], w), x["upsampled"]),
            "logits": rows(lambda f: logits_of(f, x["upsampled"], w), x["logits"]),
            "sigmoid": near(lambda f: sigmoid(f, x["logits"]), x["probabilities"]),
            "coarse": near(lambda f: average(f, x["probabilities"]), x["coarse"]),
            "probabilities": near(whole, x["probabilities"]),
        },
        "eight_bit": {
            "projected": net.limit(net.disturbed(first, True), rounded["rounded_projected"]),
            "probabilities": limit(net.disturbed(whole, True), rounded["rounded_probabilities"]),
        },
    }
    if encoder:
        of, blocks, heads = encoder
        of = {name: value.numpy().astype(np.float64) for name, value in of.items()}

        def network(f):
            at = net.layer_norm(f, x["joined"], of["embed_norm.weight"], of["embed_norm.bias"])
            for i in range(blocks):
                at = net.block(f, at, of, f"layers.{i}", heads)
            return head(f, net.layer_norm(f, at, of["final_norm.weight"], of["final_norm.bias"]), w)

        limits["f32"]["network"] = near(network, x["probabilities"])
        rounded["rounded_network"] = network(net.Exact(True))
        limits["eight_bit"]["network"] = limit(net.disturbed(network, True), rounded["rounded_network"])
    return limits, {name: value.astype(np.float32) for name, value in rounded.items()}


def run(modules, encoded):
    """Every stage of NeMo's head on `encoded`, `[row][value]`."""
    projected = modules.encoder_proj(encoded[None])
    upsampled = modules.upsample_hidden(projected)
    logits = modules.forward_speaker_logits(upsampled)
    probabilities = modules.forward_speaker_sigmoids(upsampled)
    coarse = modules.downsample_preds(probabilities, FACTOR)
    named = {"projected": projected, "upsampled": upsampled, "logits": logits, "probabilities": probabilities, "coarse": coarse}
    return {"encoded": encoded.numpy()} | {name: value[0].contiguous().numpy().copy() for name, value in named.items()}


def load(modules, state):
    """Puts the weights in. NeMo also makes a linear for older models, which it does not use here."""
    missing, extra = modules.load_state_dict(state, strict=False)
    assert not extra and set(missing) <= {"hidden_to_spks.weight", "hidden_to_spks.bias"}, (missing, extra)
    return modules.eval()


def tiny(SortformerModules):
    width, inner, speakers, rows = 32, 8, 3, 7
    modules = SortformerModules(num_spks=speakers, fc_d_model=width, tf_d_model=inner, upsample_factor=FACTOR)
    random = np.random.Generator(np.random.PCG64(20261229))
    state, table, raw = {}, [], b""
    shifts = {"encoder_proj": 8, "subpixel_upsample": 8, "first_hidden_to_hidden": 7, "single_hidden_to_spks": 7}
    for name, value in modules.state_dict().items():
        layer = name.split(".")[0]
        if layer not in shifts:
            continue
        whole = random.integers(-127, 128, value.shape)
        state[name] = torch.from_numpy((whole / 2.0 ** shifts[layer]).astype(np.float32))
        table.append({"name": name, "shape": list(value.shape), "shift": shifts[layer]})
        raw += whole.astype(np.int8).tobytes()
    assert len(table) == 8
    encoded = (random.integers(-256, 256, (rows, width)) / 128.0).astype(np.float32)
    stages = run(load(modules, state), torch.from_numpy(encoded))
    limits, rounded = limits_of(stages, state)
    about = {**net.ABOUT, "head.i8": "the weights, one signed byte each and times 2^-shift, in the order of `weights`",
             "head.f32": "little-endian f32, `[row][value]`, in the order of `stages`"}
    return {"about": about, "weights": table}, stages | rounded, limits, raw


def real(TransformerEncoder, FilterbankFeatures, SortformerModules, gguf, recording):
    # Its limits are generate_encoder.py's business, and slow.
    net.limits_of = lambda *_: ({}, {})
    _, stages, _ = net.real(TransformerEncoder, FilterbankFeatures, gguf, recording, 1e6)
    modules = SortformerModules(num_spks=8, fc_d_model=512, tf_d_model=192, use_learnable_sil_emb=True, upsample_factor=FACTOR,
                                use_activity_head=True)
    not_here = ("encoder.", "preprocessor.")
    state = {n.removeprefix("head."): gguf.tensor(n) for n in gguf.table if not n.startswith(not_here)}
    after = run(load(modules, state), torch.from_numpy(stages["encoded"]))
    stages = {"mel": stages["mel"], "joined": stages["joined"]} | after
    encoder = {n.removeprefix("encoder."): gguf.tensor(n) for n in gguf.table if n.startswith("encoder.")}
    limits, rounded = limits_of(stages, state, (encoder, 31, 8))
    return {"about": net.ABOUT}, stages | rounded, limits


def main():
    folder = pathlib.Path(sys.argv[1])
    out = HERE if len(sys.argv) == 2 else pathlib.Path(sys.argv[3]).resolve()
    files = [out / f"head.{kind}" for kind in ("json", "f32", "i8")]
    TransformerEncoder, FilterbankFeatures = net.load_nemo(folder)
    SortformerModules = net.run_audited(folder, "sortformer_modules.py", "sortformer_modules").SortformerModules
    if len(sys.argv) == 2:
        net.forbid_side_effects(files)
        manifest, stages, limits, raw = tiny(SortformerModules)
        files[2].write_bytes(raw)
    else:
        gguf = net.Gguf(pathlib.Path(sys.argv[2]))
        out.mkdir(parents=True, exist_ok=True)
        net.forbid_side_effects(files)
        manifest, stages, limits = real(TransformerEncoder, FilterbankFeatures, SortformerModules, gguf, sys.argv[4])
    manifest["stages"] = [{"name": name, "shape": list(value.shape)} for name, value in stages.items()]
    manifest["limits"] = limits
    files[0].write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    files[1].write_bytes(b"".join(value.astype("<f4").tobytes() for value in stages.values()))
    p = stages["probabilities"]
    print("probabilities", p.shape, "from", p.min(), "to", p.max(), "over 0.5:", float((p > 0.5).mean()))
    for kind, of in limits.items():
        for name, value in of.items():
            print(kind, name, value if isinstance(value, float) else {k: f"{v:.1e}" for k, v in value.items()})


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with torch.no_grad():
        main()
