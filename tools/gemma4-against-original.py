"""Compare Gemma4 runs with Google's original weights (docs/validation/parity.md,
"Q8_0 against the original model").

  score <reference.kld> <other.kld> <out.csv>
      Per-position KL divergence between two llama-perplexity
      --kl-divergence-base files over the same corpus.
  report <positions.csv>
      Summary and paired 95% block-bootstrap intervals from
      bench-results/gemma4-against-original-positions.csv.

Needs numpy."""

import csv
import sys

import numpy as np


def open_base(path):
    f = open(path, "rb")
    assert f.read(8) == b"_logits_", path
    ctx, vocab, chunks = np.fromfile(f, "<i4", 3)
    return f, int(ctx), int(vocab), int(chunks), np.fromfile(f, "<i4", ctx * chunks)


def score(reference, other, out):
    a, ctx, vocab, chunks, tokens = open_base(reference)
    b, *shape, other_tokens = open_base(other)
    assert shape == [ctx, vocab, chunks] and np.array_equal(tokens, other_tokens), "different corpus"
    record_len = 2 * ((vocab + 1) // 2) + 4

    def log_probs(f):
        record = np.fromfile(f, "<u2", record_len)
        scale, floor = record[:4].copy().view("<f4")
        return scale * record[4 : 4 + vocab].astype("f4") + floor

    with open(out, "w") as f:
        f.write("chunk,position,target,cpu_top1,cpu_lead_nats,ocelotl_top1,kld\n")
        for chunk in range(chunks):
            for row in range(ctx - 1 - ctx // 2):
                p, q = log_probs(a), log_probs(b)
                kept = p > -16  # as llama.cpp's own scorer
                kld = float((np.exp(p[kept], dtype="f8") * (p[kept].astype("f8") - q[kept])).sum())
                lead = float(p.max() - np.partition(p, -2)[-2])
                position = ctx // 2 + row
                target = tokens[chunk * ctx + position + 1]
                f.write(f"{chunk},{position},{target},{p.argmax()},{lead},{q.argmax()},{kld}\n")


def report(path):
    rows = list(csv.DictReader(open(path)))
    runs = [c[: -len("_kld")] for c in rows[0] if c.endswith("_kld")]
    kld = {r: np.array([float(x[r + "_kld"]) for x in rows]) for r in runs}
    flip = {r: np.array([x[r + "_top1"] != x["original_top1"] for x in rows]) for r in runs}
    for r in runs:
        k = kld[r]
        print(f"{r:26} mean {k.mean():.6f}  p99 {np.percentile(k, 99):.6f}  max {k.max():.3f}  top-1 flips {flip[r].sum()}")
    # Neighbouring positions are not independent: resample blocks of 64 (a
    # chosen size, not a sourced one) that never cross a chunk.
    chunk = np.array([int(x["chunk"]) for x in rows])
    blocks = []
    for c in np.unique(chunk):
        at = np.flatnonzero(chunk == c)
        blocks += [at[i : i + 64] for i in range(0, len(at), 64)]
    rng = np.random.default_rng(1)
    draws = [np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]) for _ in range(4000)]
    print("\nfirst minus second, 95% interval; below zero: the first is closer to the original")
    ours = "ocelotl_gpu_q8_0"
    for a, b in [
        (ours, "llama_cpp_cpu_q8_0"),
        (ours, "llama_cpp_cuda_q8_0"),
        ("ocelotl_gpu_q8_0_rounded", ours),
        ("ocelotl_gpu_cuda_q8_0", "llama_cpp_cpu_q8_0"),
        ("ocelotl_gpu_cuda_q8_0", "llama_cpp_cuda_q8_0"),
        ("ocelotl_gpu_cuda_q8_0", ours),
        ("ocelotl_vulkan_22fcbc4_q8_0", "llama_cpp_cpu_q8_0"),
        ("ocelotl_vulkan_22fcbc4_q8_0", "llama_cpp_cuda_q8_0"),
        ("ocelotl_vulkan_22fcbc4_q8_0", ours),
        ("ocelotl_cuda_22fcbc4_q8_0", "llama_cpp_cpu_q8_0"),
        ("ocelotl_cuda_22fcbc4_q8_0", "llama_cpp_cuda_q8_0"),
        ("ocelotl_cuda_22fcbc4_q8_0", "ocelotl_gpu_cuda_q8_0"),
        ("ocelotl_gpu_q4_k_m", "llama_cpp_cpu_q4_k_m"),
    ]:
        d = np.array(
            [
                (
                    kld[a][i].mean() - kld[b][i].mean(),
                    np.percentile(kld[a][i], 99) - np.percentile(kld[b][i], 99),
                    (flip[a][i].mean() - flip[b][i].mean()) * len(rows),
                )
                for i in draws
            ]
        )
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        print(f"{a} - {b}: mean [{lo[0]:+.6f}, {hi[0]:+.6f}]  p99 [{lo[1]:+.4f}, {hi[1]:+.4f}]  flips [{lo[2]:+.0f}, {hi[2]:+.0f}]")


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]](*sys.argv[2:])
