"""Record what llama.cpp's `llama-tokenize` makes of each text, as a fixture.

    python tools/tokenizer-fixture.py <llama-tokenize.exe> <model.gguf> <texts.json> <out.json>

`texts.json` is an earlier fixture: its texts are used again, and the ones below are added.
Verify the release zip's SHA-256 first (tools/llama-trace/README.md). One process a text;
the program reads it from a file, byte for byte.
"""

import ast
import concurrent.futures
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

# Combining marks, which Qwen3.5 keeps with the letters before them and Qwen2 does not.
MARKS = [
    "नमस्ते दुनिया", "हिन्दी में लिखा", "สวัสดีชาวโลก", "ภาษาไทยที่นี่", "cafe\u0301", "e\u0301te\u0301 nai\u0308ve",
    "Vie\u0323\u0302t Nam", "\u0301alone", "a \u0301b", "x\u0301\u0302\u0303y", "שָׁלוֹם עוֹלָם", "مَرْحَبًا", "বাংলা ভাষা",
    "தமிழ் மொழி", "မြန်မာ", "1\u0301 2\u0302", "!\u0301?", "don\u0301't", "한국어\u1100\u1161", "が\u3099か\u3099",
]  # fmt: skip
SPECIALS = [
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", "<think>\n\n</think>\n\nYes.",
    "<tool_call>\n<function=f>\n</function>\n</tool_call>", "<|endoftext|>", "a<|im_end|>b", "< |im_end|>",
    "<|vision_start|><|image_pad|><|vision_end|>",
]  # fmt: skip


def main():
    program, model, texts, out = map(pathlib.Path, sys.argv[1:])
    earlier = json.loads(texts.read_text(encoding="utf-8"))
    cases = [(c["category"], c["text"]) for c in earlier["cases"]]
    cases += [("marks", t) for t in MARKS] + [("special-tokens", t) for t in SPECIALS]
    cases = list(dict.fromkeys(cases))

    with tempfile.TemporaryDirectory() as folder:

        def ids(numbered):
            index, (_, text) = numbered
            file = pathlib.Path(folder) / f"{index}.txt"
            file.write_bytes(text.encode("utf-8"))
            command = [program, "-m", model, "-f", file, "--ids", "--no-escape", "--log-disable"]
            done = subprocess.run(command, capture_output=True, text=True, check=True)
            found = ast.literal_eval(done.stdout.strip())
            assert isinstance(found, list) and (found or not text), (text, done.stdout)
            return found

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(ids, enumerate(cases)))

    with model.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    fixture = {
        "fixture_version": 1,
        "name": out.stem,
        "generator": earlier["generator"],
        "request_flags": earlier["request_flags"],
        "vocab": {"path_hint": model.name, "sha256": digest},
        "cases": [
            {"category": category, "text": text, "ids": found}
            for (category, text), found in zip(cases, results)
        ],
    }
    text = json.dumps(fixture, ensure_ascii=False, indent=1) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(len(cases), "texts")


main()
