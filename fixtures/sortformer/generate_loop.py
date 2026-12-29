"""Expected values for whole recordings in chunks, with the speaker cache, from NVIDIA's own code.

Runs the streaming loop of NeMo's `SortformerEncLabelModel` on its encoder and head, all
unmodified, in f32 on the CPU. The limits are found as in generate_encoder.py.

    python -I generate_loop.py REFERENCE_DIR
        The tiny encoder and head of this folder, in two sets of sizes. Writes loop.json and
        loop.f32.
    python -I generate_loop.py REFERENCE_DIR MODEL.gguf OUT_DIR RECORDING.wav SIZES [draws]
        The released model on a recording. SIZES is offline or low_latency, the model card's.
        For the opt-in test. With draws, by default 0, it also finds limits, which is slow.
        Derived from the model's weights: not for the repository.

README.md says what goes in REFERENCE_DIR. Not run by any test or by CI.
"""

import ast
import hashlib
import importlib.util
import json
import math
import pathlib
import random
import sys
import types
import typing
import wave

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("generate_head", HERE / "generate_head.py")
of_head = importlib.util.module_from_spec(spec)
spec.loader.exec_module(of_head)
net = of_head.net
FACTOR = of_head.FACTOR
MODEL_SHA256 = "c98027f5907c7d863a9081223c6df5956d2418e2df5d9a4b48c90853891e0795"
METHODS = ("_call_pre_encode", "frontend_encoder", "forward_infer", "forward_streaming", "forward_streaming_step")

# Rows of 80 ms: cache, queue, chunk, look-ahead, update.
SIZES = {"offline": (264, 40, 340, 40, 300), "low_latency": (264, 264, 9, 4, 222)}
TINY_SIZES = {"few_large_chunks": (12, 4, 6, 2, 5), "many_small_chunks": (12, 8, 2, 1, 6)}


def load_loop(folder):
    """The methods of NeMo's model that make up its streaming loop, cut out as published."""
    source = (folder / "sortformer_diar_models.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != MODEL_SHA256:
        raise SystemExit("sortformer_diar_models.py is not the audited file")
    text = source.decode()
    model = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "SortformerEncLabelModel")
    alone = types.SimpleNamespace(is_available=lambda: False)
    space = {"torch": torch, "math": math, "random": random, "dist": alone, "tqdm": lambda steps, **_: steps, **vars(typing)}
    found = {n.name: n for n in model.body if isinstance(n, ast.FunctionDef) and n.name in METHODS}
    for name in METHODS:
        exec(compile("from __future__ import annotations\n" + ast.unparse(found[name]), name, "exec"), space)
    return type("Loop", (), {name: space[name] for name in METHODS})


def with_sizes(modules, sizes):
    cache, queue, chunk, ahead, update = sizes
    modules.spkcache_len, modules.fifo_len, modules.chunk_len = cache, queue, chunk
    modules.spkcache_update_period, modules.chunk_left_context, modules.chunk_right_context = update, 0, ahead
    modules.spkcache_sil_frames_per_spk = 1
    modules.subsampling_factor = FACTOR
    modules._check_streaming_parameters()
    return modules


def run(Loop, encoder, modules, mel):
    """NeMo's probabilities, `[frame][speaker]`, and what it carries over after each step."""
    loop = Loop()
    vars(loop).update(encoder=encoder, sortformer_modules=modules, transformer_encoder=None, training=False,
                      device=torch.device("cpu"), async_streaming=False, high_resolution=True, output_subsampling_factor=1,
                      upsample_factor=FACTOR)
    carried, update = [], modules.streaming_update

    def watched(**given):
        state, chunk = update(**given)
        carried.append(torch.cat([state.spkcache, state.fifo], 1)[0].numpy().copy())
        return state, chunk

    modules.streaming_update = watched
    p = loop.forward_streaming(mel.T[None], torch.tensor([len(mel)]))
    modules.streaming_update = update
    return p[0].numpy().copy(), carried


def run_again(f, mel, modules, of_encoder, blocks, heads, w):
    """The same loop in f64 with `f` in every operation. NeMo's code still picks the frames."""
    state, out = modules.init_streaming_state(), []
    chunk, ahead = modules.chunk_len * FACTOR, modules.chunk_right_context * FACTOR
    for start in range(0, len(mel), chunk):
        end = min(start + chunk, len(mel))
        piece = mel[start : min(end + ahead, len(mel))]
        piece = np.pad(piece, ((0, -len(piece) % FACTOR), (0, 0))).reshape(-1, FACTOR * mel.shape[1])
        joined = net.linear(f, piece, of_encoder["pre_encode.proj.weight"])
        before = torch.cat([state.spkcache, state.fifo], 1)[0].numpy().astype(np.float64)
        x = np.concatenate([before, joined])
        x = net.layer_norm(f, x, of_encoder["embed_norm.weight"], of_encoder["embed_norm.bias"])
        for i in range(blocks):
            x = net.block(f, x, of_encoder, f"layers.{i}", heads)
        x = net.layer_norm(f, x, of_encoder["final_norm.weight"], of_encoder["final_norm.bias"])
        p = of_head.head(f, x, w)
        rows = -(-(end - start) // FACTOR)
        out.append(p[len(before) * FACTOR :][: rows * FACTOR])
        coarse = torch.from_numpy(of_head.average(f, p).astype(np.float32))
        state, _ = modules.streaming_update(state, torch.from_numpy(joined)[None], coarse[None], 0, len(joined) - rows)
    return np.concatenate(out)[: len(mel)]


def limits_of(nemo, draws, again):
    exact = again(net.Exact())
    off = of_head.apart(nemo, exact)
    print("NeMo from the f64 loop: largest %.1e, mean %.1e" % off)
    assert off[0] < 1e-3
    rounded = again(net.Exact(True))
    limit = {kind: of_head.limit([again(net.Rounded(seed, kind == "eight_bit")) for seed in range(draws)], reference)
             for kind, reference in (("f32", exact), ("eight_bit", rounded))}
    return limit, rounded.astype(np.float32)


def fixture_weights(kind):
    about = json.loads((HERE / f"{kind}.json").read_text(encoding="utf-8"))
    raw, at, state = (HERE / f"{kind}.i8").read_bytes(), 0, {}
    for w in about["weights"]:
        whole = np.frombuffer(raw, np.int8, math.prod(w["shape"]), at).reshape(w["shape"])
        at += whole.size
        state[w["name"]] = torch.from_numpy((whole / 2.0 ** w["shift"]).astype(np.float32))
    return state


def f64(state):
    return {name: value.numpy().astype(np.float64) for name, value in state.items()}


def tiny(TransformerEncoder, SortformerModules, Loop):
    encoder_state, head_state = fixture_weights("encoder"), fixture_weights("head")
    encoder = TransformerEncoder(feat_in=4, feat_out=-1, n_layers=2, d_model=32, n_heads=2, ff_expansion=2.0, **net.SAME).eval()
    encoder.load_state_dict(encoder_state, strict=True)
    draw = np.random.Generator(np.random.PCG64(20261230))
    silence = torch.from_numpy((draw.integers(-127, 128, 32) / 64.0).astype(np.float32))
    # Not a whole number of rows, nor of chunks.
    mel = (draw.integers(-512, 512, (309, 4)) / 128.0).astype(np.float32)
    stages, cases = {"mel": mel, "silence": silence.numpy()[None]}, []
    for name, sizes in TINY_SIZES.items():
        modules = SortformerModules(num_spks=3, fc_d_model=32, tf_d_model=8, upsample_factor=FACTOR, use_learnable_sil_emb=True)
        of_head.load(modules, {**head_state, "learnable_sil_emb": silence})
        with_sizes(modules, sizes)
        p, carried = run(Loop, encoder, modules, torch.from_numpy(mel))
        again = lambda f: run_again(f, mel.astype(np.float64), modules, f64(encoder_state), 2, 2, f64(head_state))
        limits, rounded = limits_of(p, net.DRAWS, again)
        stages |= {f"{name}_probabilities": p, f"{name}_rounded": rounded}
        stages |= {f"{name}_carried_{i:02}": rows for i, rows in enumerate(carried)}
        cases.append({"name": name, "sizes": sizes, "steps": len(carried), "limits": limits})
    return {"about": net.ABOUT, "cases": cases}, stages


def real(TransformerEncoder, FilterbankFeatures, SortformerModules, Loop, gguf, recording, name, draws):
    with wave.open(recording) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16_000, 1, 2)
        audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32_768.0
    features = FilterbankFeatures(sample_rate=16_000, n_window_size=400, n_window_stride=160, window="hann", normalize="NA",
                                  n_fft=512, nfilt=128, dither=1e-5, frame_splicing=1, pad_to=16).eval()
    features.fb.copy_(gguf.tensor("preprocessor.fb")[None])
    mel, frames = features(torch.from_numpy(audio.copy())[None], torch.tensor([len(audio)]))
    mel = mel[0, :, : int(frames[0])].T.contiguous()
    encoder = TransformerEncoder(feat_in=128, feat_out=-1, n_layers=31, d_model=512, n_heads=8, ff_expansion=4.0, **net.SAME)
    encoder_state = {n.removeprefix("encoder."): gguf.tensor(n) for n in gguf.table if n.startswith("encoder.")}
    encoder.eval().load_state_dict(encoder_state, strict=True)
    modules = SortformerModules(num_spks=8, fc_d_model=512, tf_d_model=192, use_learnable_sil_emb=True, upsample_factor=FACTOR,
                                use_activity_head=True)
    state = {n.removeprefix("head."): gguf.tensor(n) for n in gguf.table if not n.startswith(("encoder.", "preprocessor."))}
    with_sizes(of_head.load(modules, state), SIZES[name])
    p, carried = run(Loop, encoder, modules, mel)
    stages, case = {"mel": mel.numpy(), f"{name}_probabilities": p}, {"name": name, "sizes": SIZES[name], "steps": len(carried)}
    if draws:
        again = lambda f: run_again(f, stages["mel"].astype(np.float64), modules, f64(encoder_state), 31, 8, f64(state))
        case["limits"], stages[f"{name}_rounded"] = limits_of(p, draws, again)
    stages |= {f"{name}_carried_{i:02}": rows for i, rows in enumerate(carried)}
    return {"about": net.ABOUT, "recording": pathlib.Path(recording).name, "cases": [case]}, stages


def main():
    folder = pathlib.Path(sys.argv[1])
    out = HERE if len(sys.argv) == 2 else pathlib.Path(sys.argv[3]).resolve()
    files = [out / f"loop.{kind}" for kind in ("json", "f32")]
    TransformerEncoder, FilterbankFeatures = net.load_nemo(folder)
    SortformerModules = net.run_audited(folder, "sortformer_modules.py", "sortformer_modules").SortformerModules
    Loop = load_loop(folder)
    gguf = net.Gguf(pathlib.Path(sys.argv[2])) if len(sys.argv) > 2 else None
    out.mkdir(parents=True, exist_ok=True)
    net.forbid_side_effects(files)
    if gguf is None:
        manifest, stages = tiny(TransformerEncoder, SortformerModules, Loop)
    else:
        draws = int(sys.argv[6]) if len(sys.argv) > 6 else 0
        manifest, stages = real(TransformerEncoder, FilterbankFeatures, SortformerModules, Loop, gguf, sys.argv[4], sys.argv[5], draws)
    manifest["stages"] = [{"name": name, "shape": list(value.shape)} for name, value in stages.items()]
    files[0].write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    files[1].write_bytes(b"".join(value.astype("<f4").tobytes() for value in stages.values()))
    for case in manifest["cases"]:
        p = stages[case["name"] + "_probabilities"]
        speaking = [round(float(s), 3) for s in (p > 0.5).mean(0)]
        print(case["name"], case["steps"], "steps", p.shape, "speaking", speaking, case.get("limits"))


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1 if len(sys.argv) == 2 else 8)
    with torch.no_grad():
        main()
