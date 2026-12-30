"""Render conversations through a GGUF's own chat template with Python's Jinja2, the way
Hugging Face's `transformers` does (`utils/chat_template_utils.py`), as a fixture.

    python tools/chat-template-fixture.py <llama.cpp b11606>/gguf-py <model.gguf> <out.json>
"""

import hashlib
import json
import pathlib
import sys

import jinja2
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader  # noqa: E402

WEATHER = {
    "type": "function",
    "function": {
        "name": "weather",
        "description": "Today's <weather> & \"more\" für Städte",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer", "default": 1}},
            "required": ["city"],
        },
    },
}


def says(role, content, **more):
    return {"role": role, "content": content, **more}


def call(**arguments):
    return {"type": "function", "function": {"name": "weather", "arguments": arguments}}


ASKED = says("user", "What is it like in Köln?")
CALLED = says(
    "assistant",
    "I'll look.",
    tool_calls=[call(city="Köln", days=2, exact=True, at=1.5, note=None), call(tags=["a", "ä<b"], z={"y": 1, "x": []})],
)
CASES = {
    "one question": {"messages": [says("user", "Hi")]},
    "spaces around a question": {"messages": [says("user", "  \n Hi there \n\n")]},
    "system first": {"messages": [says("system", " Be brief. "), says("user", "Hi")]},
    "no generation prompt": {"messages": [says("user", "Hi")], "add_generation_prompt": False},
    "thinking": {"messages": [says("user", "Hi")], "enable_thinking": True},
    "earlier thoughts are dropped": {
        "messages": [says("user", "2+2?"), says("assistant", "<think>\nEasy.\n</think>\n\n4"), says("user", "Sure?")]
    },
    "thoughts given apart": {
        "messages": [says("user", "2+2?"), says("assistant", "4", reasoning_content=" Easy. ")],
        "add_generation_prompt": False,
    },
    "tools": {"messages": [ASKED], "tools": [WEATHER]},
    "tools and system": {"messages": [says("system", "Be brief."), ASKED], "tools": [WEATHER, WEATHER]},
    "calls and answers": {
        "messages": [ASKED, CALLED, says("tool", "rain"), says("tool", "{\"sun\": 1}"), says("assistant", "Rain."), ASKED],
        "tools": [WEATHER],
    },
    "last answer from a tool": {"messages": [ASKED, CALLED, says("tool", "rain")], "tools": [WEATHER]},
    "content in parts": {
        "messages": [says("user", [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}])]
    },
    "no messages": {"messages": []},
    "system later": {"messages": [says("user", "Hi"), says("system", "Be brief.")]},
    "no question": {"messages": [says("system", "Be brief.")]},
    "unknown role": {"messages": [says("user", "Hi"), says("poet", "Ho")]},
}  # fmt: skip


def main():
    model, out = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    source = bytes(GGUFReader(model).fields["tokenizer.chat_template"].parts[-1]).decode("utf-8")

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(source)
    cases = []
    for name, case in CASES.items():
        case = {"tools": [], "add_generation_prompt": True, "enable_thinking": False} | case
        try:
            result = {"rendered": template.render(**case)}
        except jinja2.exceptions.TemplateError as error:
            result = {"refused": str(error)}
        cases.append({"name": name, **case, **result})
    fixture = {
        "generator": f"tools/chat-template-fixture.py, Jinja2 {jinja2.__version__}",
        "model": model.name,
        "template_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "cases": cases,
    }
    text = json.dumps(fixture, ensure_ascii=False, indent=1) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(len(cases), "conversations,", sum("refused" in c for c in cases), "refused")


main()
