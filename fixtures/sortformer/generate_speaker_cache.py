"""Expected values for the speaker cache, from NVIDIA's own code.

Runs NeMo's `SortformerModules.streaming_update` and `_compress_spkcache`, unmodified,
on synthetic speaker probabilities. No weights are needed. Every frame's embedding is its
own number, so the output shows exactly which frames were kept. Transformers' independent
version of the same cache is run on the same input and must agree.

    python -I generate_speaker_cache.py REFERENCE_DIR      writes speaker_cache.json beside it

README.md says what goes in REFERENCE_DIR. Not run by any test or by CI.

NeMo itself is not installed. The one file that matters is loaded as published, with small
stand-ins for what it imports: two base classes, a logger, and helpers for packed batches
that this path does not call.
"""

import ast
import collections
import hashlib
import json
import math
import pathlib
import sys
import types

import torch
from torch import nn

OUT = pathlib.Path(__file__).resolve().parent / "speaker_cache.json"
SHA256 = {
    "modular_nemotron3_diarization.py": "b5e4cb1200516e8cf4862995a11b0fa5bbe8bfcc3dfd09ff2ef427bf7ac5419c",
    "sortformer_modules.py": "7765bb73e31adf73b98931d512f87c2fdf8e3067de44560213fd063e5780e04a",
}
SPEAKERS, CACHE, SILENCE = 8, 264, -1.0


def forbid_side_effects():
    """Fail on any network or process use, and on writes to any other file."""

    def hook(event, args):
        if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.system", "os.startfile", "winreg.")):
            raise RuntimeError(f"reference code tried {event}")
        if event == "open" and isinstance(args[1], str) and set(args[1]) & set("wax+"):
            if not isinstance(args[0], str | pathlib.Path) or pathlib.Path(args[0]).resolve() != OUT:
                raise RuntimeError(f"reference code tried to write {args[0]}")

    sys.addaudithook(hook)


def read_checked(name):
    data = (pathlib.Path(sys.argv[1]) / name).read_bytes()
    if name in SHA256 and hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise SystemExit(f"{name} is not the audited file")
    return data.decode("utf-8")


def load_nemo():
    def module(name, **contents):
        m = types.ModuleType(name)
        m.__dict__.update(contents)
        sys.modules[name] = m

    def unused(*_, **__):
        raise RuntimeError("the packed path is not part of this reference")

    for package in ("nemo", "nemo.core", "nemo.core.classes", "nemo.collections", "nemo.collections.asr",
                    "nemo.collections.asr.parts"):
        module(package, __path__=[])
    log = types.SimpleNamespace(info=lambda *_: None, warning=lambda m: print("NeMo warning:", m))
    module("nemo.utils", logging=log)
    module("nemo.core.classes.module", NeuralModule=type("NeuralModule", (nn.Module,), {}))
    module("nemo.core.classes.exportable", Exportable=type("Exportable", (), {}))
    module("nemo.collections.asr.parts.packed_sequence", PackedEncoderActivations=object,
           lengths_to_cu_seqlens=unused, packed_slot_layout=unused)
    space = types.ModuleType("sortformer_modules")
    sys.modules["sortformer_modules"] = space
    exec(compile(read_checked("sortformer_modules.py"), "sortformer_modules.py", "exec"), space.__dict__)
    return space.SortformerModules


def load_transformers_cache():
    """Only the cache class, cut out of its file as published."""
    source = read_checked("modular_nemotron3_diarization.py")
    name = "Nemotron3DiarizationSpeakerCache"
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == name)
    space = {"torch": torch, "nn": nn, "math": math, "is_torchdynamo_compiling": lambda: True,
             "Nemotron3DiarizationStreamingConfig": object}
    exec(compile("from __future__ import annotations\n" + ast.get_source_segment(source, node), name, "exec"), space)
    return space[name]


# --- synthetic recordings ---------------------------------------------------------------------
#
# Probabilities are whole numbers of 1/65,536, so any language works out the same f32 from the
# recipe in the fixture: no arrays are stored. A segment is [speaker, start, end, low, high];
# the last one that covers a frame counts, and a speaker outside all of them is quiet.

ONE = 65_536
QUIET = (64, 2_600)  # up to 0.04
PLACEHOLDER = 655  # what the network says of a silence slot, 0.01
WOBBLE = 262  # 0.004


def mix(*words):
    """A 32-bit hash of up to four numbers: FNV-1a over the words, then a murmur3 finish."""
    h = 0x811C9DC5
    for word in words:
        h = ((h ^ (word & 0xFFFFFFFF)) * 0x01000193) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


def level(recipe, frame, speaker):
    low, high = QUIET
    for who, start, end, a, b in recipe["segments"]:
        if who == speaker and start <= frame < end:
            low, high = a, b
    return low + mix(recipe["seed"], frame, speaker) % (high - low)


def turns(frames, speakers, seed, first=0):
    """Speakers arrive in channel order, then take turns, sometimes over each other."""
    segments, at, turn = [], first, 0
    while at < frames:
        known = min(speakers, 1 + (at - first) // 60)
        who = turn if turn < known else mix(seed, turn, 1) % known
        long = 20 + mix(seed, turn, 2) % 70
        segments.append([who, at, min(at + long, frames), 56_400, 65_200])  # 0.86 to 0.995
        overlap = mix(seed, turn, 3) % 100 < 15
        at += (long - long * 2 // 5) if overlap else (long + mix(seed, turn, 4) % 12)
        turn += 1
    return segments


def recordings(frames):
    loud, unsure, faint = (56_400, 65_200), (36_000, 63_600), (36_000, 52_400)
    brief = turns(frames, 2, 20)
    # Speaker 2 has 9 clear frames, fewer than the 16 that shut out its overlapped ones.
    brief += [[2, 150, 159, *loud], [2, 200, 240, *faint], [0, 200, 240, *loud]]
    segments = {
        "silence": [],
        "one_speaker": [[0, 10, frames, *loud]],
        "two_speakers": turns(frames, 2, 11),
        "eight_speakers": turns(frames, 8, 12),
        "heavy_overlap": [[s, s * 25, frames, *unsure] for s in range(4)],
        "brief_speaker": brief,
        # Around the 0.5 that counts as speech and the 0.25 the logarithms are cut at.
        "near_thresholds": [[s, 0, frames, 13_100, 52_400] for s in range(SPEAKERS)],
    }
    return {n: {"frames": frames, "seed": 100 + i, "segments": v} for i, (n, v) in enumerate(segments.items())}


# --- runs ------------------------------------------------------------------------------------

GEOMETRY = {  # the model card's: queue, chunk, look-ahead, update
    "offline": (40, 340, 40, 300),
    "low_latency": (264, 9, 4, 222),
}


def modules(nemo, geometry):
    fifo, chunk, ahead, update = GEOMETRY[geometry]
    m = nemo(num_spks=SPEAKERS, fc_d_model=1, spkcache_len=CACHE, fifo_len=fifo, chunk_len=chunk,
             spkcache_update_period=update, chunk_left_context=0, chunk_right_context=ahead,
             spkcache_sil_frames_per_spk=1, use_learnable_sil_emb=True, upsample_factor=8).eval()
    m._check_streaming_parameters()
    with torch.no_grad():
        m.learnable_sil_emb.fill_(SILENCE)
    return m


def transformers_cache(cls, geometry):
    fifo, _, _, update = GEOMETRY[geometry]
    config = types.SimpleNamespace(
        fifo_length=fifo, speaker_cache_update_period=update, speaker_cache_length=CACHE,
        speaker_cache_silence_frames_per_speaker=1, prediction_score_threshold=0.25, latest_frames_score_boost=0.05,
        strong_boost_rate=0.75, weak_boost_rate=1.5, min_positive_scores_rate=0.5, num_speakers=SPEAKERS,
        subsampling_factor=8)
    cache = cls(config)
    # Its own version averages eight 10 ms outputs. These probabilities are already averages.
    cache._pool_probs = lambda probs, _mask: probs
    return cache


def ids(t):
    """Embeddings back to frame numbers; -1 is the silence embedding."""
    return [int(v) for v in t.flatten().tolist()]


def margins(m, preds):
    """How near the choice was: the least gap between a score kept and one dropped, in the final pick
    and in both boosts. The steps are NeMo's own."""
    per = CACHE // SPEAKERS - 1
    s = m._disable_low_scores(preds, m._get_log_pred_scores(preds), math.floor(per * m.min_pos_scores_rate))
    s[:, CACHE:, :] += m.scores_boost_latest
    gaps = {}

    def gap(name, values, k):
        v = torch.sort(values.flatten(), descending=True).values
        if k < len(v) and torch.isfinite(v[k - 1]) and torch.isfinite(v[k]):
            gaps[name] = min(gaps.get(name, math.inf), float(v[k - 1] - v[k]))

    for name, rate, factor in (("strong", m.strong_boost_rate, 2), ("weak", m.weak_boost_rate, 1)):
        k = math.floor(per * rate)
        for speaker in range(SPEAKERS):
            gap(name, s[0, :, speaker], k)
        s = m._boost_topk_scores(s, k, scale_factor=factor)
    gap("final", s, CACHE - SPEAKERS)
    return gaps


def step_probs(recipe, frame_ids, step):
    """What the network would say for these frames at this step. It changes a little from step to step,
    so using a stored value where a fresh one belongs, or the reverse, shows."""
    rows = []
    for place, frame in enumerate(frame_ids):
        row = []
        for speaker in range(SPEAKERS):
            base = PLACEHOLDER if frame < 0 else level(recipe, frame, speaker)
            wobble = mix(recipe["seed"] + 1_000, step, place, speaker) % (2 * WOBBLE + 1) - WOBBLE
            row.append(min(max(base + wobble, 32), ONE - 32) / ONE)
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)[None]


def lower_index_wins(x, k, dim=-1, largest=True, sorted=True):
    """`torch.topk` with a rule for exact ties, which it leaves open. NeMo-Speech.cpp has the same one."""
    assert largest
    i = torch.sort(x, dim=dim, descending=True, stable=True).indices.narrow(dim, 0, k)
    return torch.gather(x, dim, i), i


def stream(nemo, hf, geometry, truth):
    m, other = modules(nemo, geometry), transformers_cache(hf, geometry)
    fifo_len, chunk_len, ahead, _ = GEOMETRY[geometry]
    state, steps, worst = m.init_streaming_state(), [], {}
    compress = m._compress_spkcache

    def watched(emb_seq, preds, mean_sil_emb, permute_spk=False):
        for name, gap in margins(m, preds.clone()).items():
            worst[name] = min(worst.get(name, math.inf), gap)
        return compress(emb_seq=emb_seq, preds=preds, mean_sil_emb=mean_sil_emb, permute_spk=permute_spk)

    m._compress_spkcache = watched
    for step, start in enumerate(range(0, truth["frames"], chunk_len)):
        end = min(start + chunk_len, truth["frames"])
        seen = list(range(start, min(end + ahead, truth["frames"])))
        rc = len(seen) - (end - start)
        chunk = torch.tensor(seen, dtype=torch.float32)[None, :, None]
        frames = ids(state.spkcache) + ids(state.fifo) + seen
        probs = step_probs(truth, frames, step)
        inputs = torch.cat([state.spkcache, state.fifo, chunk], dim=1)
        assert torch.equal(other.get_embeds(chunk), inputs[:, : -len(seen)]), "the two caches went apart"
        state, emitted = m.streaming_update(state, chunk, probs, lc=0, rc=rc)
        other.update(inputs, probs, torch.tensor([SILENCE]), end - start)
        assert torch.equal(emitted, probs[:, len(frames) - len(seen): len(frames) - rc])
        cached = state.spkcache_preds is not None
        steps.append({"frames": len(frames), "chunk": end - start, "look_ahead": rc, "probs": probs[0],
                      "cache": ids(state.spkcache), "queue": ids(state.fifo),
                      "compressed": bool(state.spkcache_compressed),
                      "cache_probs": state.spkcache_preds[0] if cached else None})
        n = other.num_cache_frames
        assert ids(other.embeds[:, :n]) == steps[-1]["cache"], f"step {step}: different frames kept"
        assert ids(other.fifo[:, : other.num_fifo_frames]) == steps[-1]["queue"], f"step {step}: different queue"
        if cached and state.spkcache_compressed:
            assert torch.equal(other.probs[:, :n], state.spkcache_preds), f"step {step}: different probabilities"
    return steps, worst


def main():
    nemo, hf = load_nemo(), load_transformers_cache()
    as_published = torch.topk
    cases = []
    for geometry, frames in (("offline", 1900), ("low_latency", 1100)):
        for name, recipe in recordings(frames).items():
            torch.topk = as_published
            published, gaps = stream(nemo, hf, geometry, recipe)
            torch.topk = lower_index_wins
            steps, _ = stream(nemo, hf, geometry, recipe)
            # The rule may only change the order of equal frames, never which are kept.
            for a, b in zip(published, steps):
                assert collections.Counter(a["cache"]) == collections.Counter(b["cache"]) and a["queue"] == b["queue"]
            tied = sum(a["cache"] != b["cache"] for a, b in zip(published, steps))
            changes, before = [], []
            for i, s in enumerate(steps):
                if s["cache"] != before:
                    before = s["cache"]
                    probs = (s["cache_probs"] * ONE).round().int().tolist()
                    digest = 0
                    for value in (v for row in probs for v in row):
                        digest = mix(digest, value)
                    changes.append({"step": i, "compressed": s["compressed"], "cache": before, "probs_hash": digest})
            fifo, chunk, ahead, update = GEOMETRY[geometry]
            cases.append({"name": f"{geometry}/{name}", "fifo_len": fifo, "chunk_len": chunk, "look_ahead": ahead,
                          "update_period": update, **recipe, "steps": len(steps), "final_queue": steps[-1]["queue"],
                          "cache_changes": changes, "steps_reordered_by_the_tie_rule": tied,
                          "least_score_gap": min((v for v in gaps.values() if v > 0), default=None)})
            last = collections.Counter(before)
            print(f"{geometry:12}{name:16} steps={len(steps):4} changes={len(changes):2} silence={last[-1]:3} "
                  f"kept={len(last) - (last[-1] > 0):3} reordered={tied:3} least_gap={cases[-1]['least_score_gap']}")
    torch.topk = as_published
    about = {"nemo": "NVIDIA-NeMo/NeMo 3d4a2ceb8bd8adf81e7ab6ba615f28d188636c73",
             "transformers": "huggingface/transformers 6081979a714407df8e8541fd6e4926b380271f94",
             "torch": torch.__version__, "speakers": SPEAKERS, "cache_len": CACHE,
             "ties": "the lower index wins; this rule is NeMo-Speech.cpp's, NeMo leaves it open"}
    OUT.write_text(json.dumps({"about": about, "cases": cases}, separators=(",", ":")) + "\n",
                                            encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)  # imports much of PyTorch, so before the guard
    torch.set_num_threads(1)
    forbid_side_effects()
    main()
