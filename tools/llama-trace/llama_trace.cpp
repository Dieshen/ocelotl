// Writes llama.cpp's own tensors, whole, for comparison with ocelotl's.
// See README.md. Usage:
//   llama_trace <model.gguf> <prompt.txt or tokens.u32> <out dir> <name regex> [tokens]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <string>
#include <vector>

#define NOMINMAX
#include <windows.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

struct Trace {
    std::regex            wanted;
    std::filesystem::path dir;
    std::map<std::string, int> seen;
    int                   written = 0;
};

[[noreturn]] static void fail(const std::string & why) {
    std::fprintf(stderr, "llama_trace: %s\n", why.c_str());
    std::exit(1);
}

static void write_file(const std::filesystem::path & path, const void * data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(data), static_cast<std::streamsize>(bytes));
    if (!out) fail("cannot write " + path.string());
}

static bool on_tensor(ggml_tensor * t, bool ask, void * user) {
    auto & trace = *static_cast<Trace *>(user);
    const bool wanted = std::regex_match(t->name, trace.wanted);
    if (ask) return wanted;
    if (!wanted) return true;
    if (t->type != GGML_TYPE_F32) fail(std::string(t->name) + " is not f32");

    // Views may have gaps between rows, so every value goes through its strides.
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> values;
    values.reserve(static_cast<size_t>(ggml_nelements(t)));
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++)
                    values.push_back(*reinterpret_cast<const float *>(
                        raw.data() + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0]));

    // A name used twice gets a number: the graph renames a tensor as it goes on.
    const int   count = trace.seen[t->name]++;
    std::string name  = t->name;
    if (count > 0) name += "." + std::to_string(count + 1);
    std::vector<uint8_t> file(32 + values.size() * 4);
    std::memcpy(file.data(), t->ne, 32);
    std::memcpy(file.data() + 32, values.data(), values.size() * 4);
    write_file(trace.dir / (name + ".f32"), file.data(), file.size());
    trace.written++;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) fail("usage: llama_trace <model.gguf> <prompt.txt or tokens.u32> <out dir> <name regex> [tokens]");
    Trace trace;
    trace.dir    = argv[3];
    trace.wanted = std::regex(argv[4]);
    std::filesystem::create_directories(trace.dir);
    if (!std::filesystem::is_empty(trace.dir)) fail("the output folder is not empty");

    std::ifstream in(argv[2], std::ios::binary);
    if (!in) fail("cannot read the prompt");
    const std::string prompt((std::istreambuf_iterator<char>(in)), {});

    // Only the backends beside this program: a CPU release folder gives the CPU.
    // The folder comes from the system: argv[0] may be relative to another one.
    std::wstring self(32768, L'\0');
    const DWORD  len = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
    if (len == 0 || len >= self.size()) fail("cannot find this program's folder");
    self.resize(len);
    const auto here = std::filesystem::path(self).parent_path().string();
    ggml_backend_load_all_from_path(here.c_str());
    llama_backend_init();

    auto model_params         = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) fail("cannot load the model");
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens;
    if (std::filesystem::path(argv[2]).extension() == ".u32") {
        tokens.resize(prompt.size() / 4);
        std::memcpy(tokens.data(), prompt.data(), tokens.size() * 4);
    } else {
        tokens.resize(prompt.size() + 8);
        const int n = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()), tokens.data(),
                                     static_cast<int32_t>(tokens.size()), llama_vocab_get_add_bos(vocab), true);
        tokens.resize(std::max(n, 0));
    }
    if (argc > 5) tokens.resize(std::min<size_t>(tokens.size(), std::strtoul(argv[5], nullptr, 10)));
    if (tokens.empty()) fail("the prompt has no tokens");

    // One pass over the whole prompt, with logits for every token: otherwise the
    // last layer keeps only the last row.
    auto params              = llama_context_default_params();
    params.n_ctx             = static_cast<uint32_t>(tokens.size());
    params.n_batch           = params.n_ctx;
    params.n_ubatch          = params.n_ctx;
    params.n_outputs_max     = params.n_ctx;
    params.cb_eval           = on_tensor;
    params.cb_eval_user_data = &trace;
    llama_context * ctx = llama_init_from_model(model, params);
    if (!ctx) fail("cannot make a context");
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    for (size_t i = 0; i < tokens.size(); i++) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = static_cast<llama_pos>(i);
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    if (llama_decode(ctx, batch) != 0) fail("the pass failed");
    llama_synchronize(ctx);
    write_file(trace.dir / "tokens.u32", tokens.data(), tokens.size() * 4);
    std::printf("%zu tokens, %d tensors in %s\n", tokens.size(), trace.written, trace.dir.string().c_str());
    if (trace.written == 0) fail("no tensor matched");
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
