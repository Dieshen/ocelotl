"""Expected log-mel for Sortformer's front end, from NVIDIA's own code.

Runs NeMo's `FilterbankFeatures`, unmodified, on pieces of the recordings in fixtures/asr,
with the filterbank of the released model file in place of the one it would build.

    python -I generate_front_end.py REFERENCE_DIR      writes front_end.json and front_end.f32

README.md says what goes in REFERENCE_DIR. Not run by any test or by CI.
"""

import hashlib
import json
import pathlib
import struct
import sys
import types
import wave

import torch

HERE = pathlib.Path(__file__).resolve().parent
OUT = [HERE / "front_end.json", HERE / "front_end.f32"]
FEATURES_SHA256 = "456702961c4c280a020daf2a5ded889a2d3efd4f2c35184b4455dd0c6142f3c1"
BANDS, BINS = 128, 257

# name, recording, first sample, samples. Around the 160 samples of a frame, under one window
# of 512, and longer; speech at an ordinary level and at -30 dBFS.
CASES = [
    ("under_one_frame", "parity_jfk", 16_000, 159),
    ("one_frame", "parity_jfk", 16_000, 160),
    ("under_one_window", "parity_jfk", 16_000, 300),
    ("just_under_ten_frames", "parity_jfk", 16_000, 1_599),
    ("ten_frames", "parity_jfk", 16_000, 1_600),
    ("just_over_ten_frames", "parity_jfk", 16_000, 1_601),
    ("a_second", "parity_jfk", 16_000, 16_000),
    ("quiet", "parity_long_quiet", 48_000, 8_000),
]


def forbid_side_effects():
    """Fail on any network or process use, and on writes to any other file."""

    def hook(event, args):
        if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.system", "os.startfile", "winreg.")):
            raise RuntimeError(f"reference code tried {event}")
        if event == "open" and isinstance(args[1], str) and set(args[1]) & set("wax+"):
            if not isinstance(args[0], str | pathlib.Path) or pathlib.Path(args[0]).resolve() not in OUT:
                raise RuntimeError(f"reference code tried to write {args[0]}")

    sys.addaudithook(hook)


def load_features(folder):
    """`FilterbankFeatures` on stand-ins for what its file imports and this path does not call."""
    source = (folder / "features.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != FEATURES_SHA256:
        raise SystemExit("features.py is not the audited file")

    def module(name, **contents):
        m = types.ModuleType(name)
        m.__dict__.update(contents)
        sys.modules[name] = m
        return m

    def unused(*_, **__):
        raise RuntimeError("not part of this reference")

    for package in ("nemo", "nemo.collections", "nemo.collections.asr", "nemo.collections.asr.parts",
                    "nemo.collections.asr.parts.preprocessing", "nemo.collections.common", "nemo.collections.common.parts"):
        module(package, __path__=[])
    module("nemo.utils", logging=types.SimpleNamespace(info=lambda *_: None, debug=lambda *_: None, warning=print))
    module("nemo.collections.asr.parts.packed_sequence", PackedEncoderActivations=object, _new_packed_encoder_activations=unused)
    module("nemo.collections.asr.parts.preprocessing.perturb", AudioAugmentor=object)
    module("nemo.collections.asr.parts.preprocessing.segment", AudioSegment=object)
    module("nemo.collections.common.parts.utils", build_module=unused)
    # Its filterbank is replaced below, so none is built.
    module("librosa", filters=types.SimpleNamespace(mel=lambda **_: [[0.0] * BINS] * BANDS))
    space = module("features")
    exec(compile(source, "features.py", "exec"), space.__dict__)
    return space.FilterbankFeatures


def read_filterbank(path):
    """`preprocessor.fb`, `[band][bin]`, from the GGUF or its first 2 MiB."""
    data, at = path.read_bytes(), 4
    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def read(kind):
        nonlocal at
        (value,) = struct.unpack_from("<" + kind, data, at)
        at += struct.calcsize("<" + kind)
        return value

    def text():
        nonlocal at
        size = read("Q")
        at += size
        return data[at - size : at].decode()

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            item = read("I")
            return [value(item) for _ in range(read("Q"))]
        return read(scalars[kind])

    assert data[:4] == b"GGUF" and read("I") == 3
    tensors, pairs = read("Q"), read("Q")
    meta = {}
    for _ in range(pairs):
        key = text()
        meta[key] = value(read("I"))
    found = {}
    for _ in range(tensors):
        name = text()
        shape = [read("Q") for _ in range(read("I"))]
        found[name] = (shape, read("I"), read("Q"))
    align = meta.get("general.alignment", 32)
    shape, kind, offset = found["preprocessor.fb"]
    assert shape == [BINS, BANDS] and kind == 0, "an f32 filterbank"
    start = (at + align - 1) // align * align + offset
    flat = struct.unpack_from(f"<{BINS * BANDS}f", data, start)
    return [flat[b * BINS : (b + 1) * BINS] for b in range(BANDS)]


def read_audio(name, start, samples):
    with wave.open(str(HERE.parent / "asr" / f"{name}.wav")) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16_000, 1, 2)
        w.setpos(start)
        raw = w.readframes(samples)
    assert len(raw) == 2 * samples
    return torch.tensor(struct.unpack(f"<{samples}h", raw), dtype=torch.float32) / 32_768.0


def main():
    folder = pathlib.Path(sys.argv[1])
    bank = read_filterbank(folder / "model.gguf")
    # As in the released model_config.yaml; the rest are AudioToMelSpectrogramPreprocessor's defaults.
    nemo = load_features(folder)(
        sample_rate=16_000, n_window_size=400, n_window_stride=160, window="hann", normalize="NA", n_fft=512,
        nfilt=BANDS, dither=1e-5, frame_splicing=1, pad_to=16,
    ).eval()
    nemo.fb.copy_(torch.tensor(bank)[None])
    cases, values = [], b""
    for name, recording, start, samples in CASES:
        audio = read_audio(recording, start, samples)
        mel, frames = nemo(audio[None], torch.tensor([samples]))
        frames = int(frames[0])
        rows = mel[0, :, :frames].T.contiguous()
        cases.append({"name": name, "recording": recording, "start": start, "samples": samples, "frames": frames})
        values += struct.pack(f"<{rows.numel()}f", *rows.flatten().tolist())
        print(name, samples, "samples", frames, "frames")
    # The table itself stays out of the fixture. The test builds it, and holds it to this.
    # Adding 0 makes its one -0.0 a 0.0, which is the same weight.
    table = 0xCBF29CE484222325
    for byte in struct.pack(f"<{BANDS * BINS}f", *(w + 0.0 for band in bank for w in band)):
        table = ((table ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    about = {"nemo": "NVIDIA-NeMo/NeMo 3d4a2ceb8bd8adf81e7ab6ba615f28d188636c73", "torch": torch.__version__,
             "filterbank": "preprocessor.fb of nvidia/Nemotron-3-Diarization 52a432672732425e4c19765b9fec9b5810e6f4ba, q8_0.gguf",
             "values": "front_end.f32: little-endian f32, [frame][band], the cases in order"}
    OUT[0].write_text(json.dumps({"about": about, "cases": cases, "filterbank_fnv1a": f"{table:016x}"}, separators=(",", ":")) + "\n",
                      encoding="utf-8", newline="\n")
    OUT[1].write_bytes(values)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    torch.use_deterministic_algorithms(True)  # imports much of PyTorch, so before the guard
    torch.set_num_threads(1)
    forbid_side_effects()
    with torch.no_grad():
        main()
