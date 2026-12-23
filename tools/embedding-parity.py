#!/usr/bin/env python3
"""Check an ocelotl text embedder against llama.cpp on the same GGUF.

llama.cpp tokenizes, so this isolates the model from the tokenizer. Texts cover
short and long input, several scripts, and a query with the model's prefix.

    tools/embedding-parity.py --gguf M.gguf --model harrier-270m --llama DIR/bin
    ... --gpu cubecl-vulkan        also run ocelotl's device path, in f32 and f16

Exit 1 when any cosine is below the bar, or the two rank the corpus differently.
"""
import argparse, json, math, os, pathlib, re, subprocess, sys, tempfile

INSTRUCT = ("Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
            "Query: ")
#          test path, env var naming the GGUF, llama.cpp pooling, query prefix
MODELS = {
    "embeddinggemma-300m": ("gemma::embedding", "OCELOTL_EMBGEMMA_GGUF", "mean",
                            "task: search result | query: "),
    "harrier-270m": ("gemma::embedding", "OCELOTL_EMBGEMMA_GGUF", "last", INSTRUCT),
    "pplx-0.6b": ("qwen::pplx_embed", "OCELOTL_PPLX_GGUF", "mean", ""),
    "harrier-0.6b": ("qwen::pplx_embed", "OCELOTL_PPLX_GGUF", "last", INSTRUCT),
}
QUERIES = ["how do I know my backup really worked", "tallest peak in Japan", "easy lentil recipe",
           "¿cuándo se registra un apagado inesperado?", "日本で一番高い山は？"]
DOCS = [
    "A backup that copies nothing still exits with status zero, so check what arrived.",
    "Mount Fuji is the highest mountain in Japan, at 3,776 metres.",
    "Rust's borrow checker rejects two mutable references to the same value.",
    "Windows writes event 41 when the machine next starts, not when it lost power.",
    "Simmer the lentils with cumin for twenty minutes and finish with lemon.",
    "富士山は日本で最も高い山で、標高は3776メートルです。",
    "تعمل النسخ الاحتياطية فقط إذا تحققت من استعادتها.",
    "fn main() { let v: Vec<u32> = (0..10).collect(); println!(\"{v:?}\"); }",
    "Yes.",
]
FILLER = ("The history of the lighthouse is recorded in a ledger kept by its keepers. Each entry gives "
          "the weather, the ships that passed, and the oil that was burned. ")


def texts(prefix):
    # About 700 and 1,500 tokens: past Gemma 3's 512-token sliding window.
    long = [FILLER * 22 + DOCS[4], FILLER * 47 + DOCS[1]]
    return [prefix + q for q in QUERIES], DOCS + long


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--gguf", required=True)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--llama", required=True, help="directory holding llama-embedding")
    p.add_argument("--gpu", help="cargo feature for the device path, e.g. cubecl-vulkan")
    p.add_argument("--bar", type=float, help="lowest cosine to accept: 0.9999, or 0.999 with --quantized")
    p.add_argument("--quantized", action="store_true",
                   help="for a Q8_0 file: the ranking is shown but not required, since both programs\n"
                        "round and neither is the reference. pplx needs --bar 0.995")
    p.add_argument("--skip-long", action="store_true",
                   help="for EmbeddingGemma, whose sliding window ocelotl does not apply past 512 tokens")
    a = p.parse_args()
    module, env_gguf, pooling, prefix = MODELS[a.model]
    gguf, llama = os.path.abspath(a.gguf), pathlib.Path(a.llama)
    queries, docs = texts(prefix)
    bar = a.bar or (0.999 if a.quantized else 0.9999)
    if a.skip_long:
        docs = docs[:-2]
    everything = queries + docs

    ids, ref = [], []
    for t in everything:
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write(t)
            f.flush()
            # The ids come from llama-embedding itself. `llama-tokenize` leaves out the
            # EOS that `llama-embedding` adds for BPE vocabularies, and with last-token
            # pooling that one token decides the whole vector.
            r = subprocess.run([llama / "llama-embedding", "-m", gguf, "-f", f.name, "--embd-separator", "<#none#>",
                                "--pooling", pooling, "--embd-normalize", "2", "--embd-output-format", "json",
                                "--verbose-prompt", "-c", "8192", "-b", "8192", "-ub", "8192", "-t", "8", "-ngl", "0"],
                               capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr[-2000:])
        log = r.stderr + r.stdout
        count = re.search(r"number of tokens in prompt = (\d+)", log)
        row = [int(x) for x in re.findall(r"^ *(\d+) -> '", log, re.M)]
        if not count or int(count[1]) != len(row):
            sys.exit(f"read {len(row)} token ids, llama-embedding says {count and count[1]}: {t[:50]!r}")
        ids.append(row)
        ref.append(json.JSONDecoder().raw_decode(r.stdout[r.stdout.index('{\n'):])[0]["data"][0]["embedding"])

    dot = lambda x, y: sum(p * q for p, q in zip(x, y))
    order = lambda e: [sorted(range(len(docs)), key=lambda d: -dot(e[q], e[len(queries) + d]))
                       for q in range(len(queries))]
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        tokens = pathlib.Path(tmp) / "tokens"
        tokens.write_text("".join(" ".join(map(str, r)) + "\n" for r in ids))
        for gpu in [False, "F32", "F16"] if a.gpu else [False]:
            out = pathlib.Path(tmp) / "out"
            out.unlink(missing_ok=True)
            env = dict(os.environ, OCELOTL_BENCH_TOKENS=str(tokens), OCELOTL_EMBED_OUT=str(out), **{env_gguf: gguf})
            cmd = ["cargo", "test", "--release", "-q", "-p", "ocelotl-models"]
            if gpu:
                env["OCELOTL_EMBED_GPU"] = "1"
                if gpu == "F16":
                    env["OCELOTL_EMBED_F16"] = "1"
                cmd += ["--features", a.gpu]
            cmd += ["--lib", f"{module}::tests::dump_embeddings_for_parity", "--", "--ignored", "--exact"]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if r.returncode or not out.exists():
                sys.exit((r.stdout + r.stderr)[-3000:])
            got = [[float(x) for x in line.split()] for line in out.read_text().splitlines()]
            assert len(got) == len(ref) and all(len(g) == len(e) for g, e in zip(got, ref)), "shape mismatch"
            cos = [dot(g, e) / math.sqrt(dot(g, g) * dot(e, e)) for g, e in zip(got, ref)]
            worst = min(range(len(cos)), key=cos.__getitem__)
            same = order(got) == order(ref)
            ok = min(cos) >= bar and (same or a.quantized)
            failed |= not ok
            print(f"{a.model} {f'GPU {gpu}' if gpu else 'CPU'}: {'PASS' if ok else 'FAIL'}  worst cosine {min(cos):.7f} "
                  f"({len(ids[worst])} tokens)  same ranking: {same}  texts {len(cos)}, "
                  f"{min(map(len, ids))}-{max(map(len, ids))} tokens", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
