# llama-trace

Writes llama.cpp's own tensors, whole, while it reads one prompt on the CPU, so that a
model here can be compared with it layer by layer. `llama-debug` prints only the ends of
each tensor.

| step | command |
|---|---|
| 1. verify the zip | SHA-256 of `llama-b11606-bin-win-cpu-x64.zip` must be `8c0f4f2a1b808eebe00e738edf027cceea1aa9e6c883618bd37151666093f1b4` |
| 2. extract | into a new empty folder; the program goes beside the DLLs, and uses only the backends there |
| 3. build | in an MSVC prompt: `cl /O2 /EHsc /std:c++17 /DLLAMA_SHARED /DGGML_SHARED /DGGML_BACKEND_SHARED /I <src>\include /I <src>\ggml\include llama_trace.cpp /link llama.lib ggml.lib ggml-base.lib` |
| 4. run | `llama_trace.exe <model.gguf> <prompt.txt or tokens.u32> <new folder> <name regex> [tokens]` |

`<src>` is llama.cpp at b11606; its build gives the three import libraries.

Every match of the regex becomes `<name>.f32`: `int64 ne[4]`, then the values, `ne[0]`
fastest. A name the graph uses again gets a number: `ffn_out-3.2.f32`. `tokens.u32` holds
the token ids, and can be given instead of a text. The whole prompt is one pass, with logits asked for every token; without
that the last layer keeps only the last row.
