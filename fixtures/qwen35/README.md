# qwen35

`tiny/` is a random `qwen35` model of 78 KB (`model.gguf`) and what llama.cpp makes of it:
its tensors after each layer and the logits, for the 40 tokens in `tokens.u32`. Nothing in
it comes from a published model.

| step | command |
|---|---|
| model and prompt | `python tools/llama-trace/make_tiny_qwen35.py <llama.cpp b11606>/gguf-py <folder>` |
| tensors | `llama_trace.exe <folder>/model.gguf <folder>/prompt.u32 <new folder> "(model\.input_embed\|l_out-.*\|attn_output-.*\|result_norm\|result_output)"` |

Made on 2026-12-30 with the official b11606 CPU release (see `tools/llama-trace`).
