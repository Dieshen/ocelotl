// Time llama.cpp embedding every line of a token file, batched by length: the
// other side of the `*_bench` tests in `gemma::embedding` and `qwen::pplx_embed`.
//
//   g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include llama-bulk-embed.cpp -o bulk
//       -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
//   ./bulk MODEL TOKENS MAX_SEQS MAX_TOKENS THREADS GPU_LAYERS REPEATS
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int c, char **a) {
    if (c < 8) return 2;
    std::vector<std::vector<llama_token>> t; std::ifstream f(a[2]); std::string l;
    while (std::getline(f, l)) { std::istringstream s(l); std::vector<llama_token> v; int x; while (s >> x) v.push_back(x); if (!v.empty()) t.push_back(v); }
    int ms = atoi(a[3]), mt = atoi(a[4]), th = atoi(a[5]), rep = atoi(a[7]);
    llama_log_set([](ggml_log_level lv, const char *m, void *) { if (lv == GGML_LOG_LEVEL_ERROR) fputs(m, stderr); }, nullptr);
    ggml_backend_load_all(); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = atoi(a[6]);
    auto *m = llama_model_load_from_file(a[1], mp); if (!m) return 3;
    auto cp = llama_context_default_params(); cp.embeddings = true; cp.n_seq_max = ms; cp.kv_unified = true; cp.n_ctx = mt; cp.n_batch = cp.n_ubatch = mt; cp.n_threads = cp.n_threads_batch = th;
    auto *x = llama_init_from_model(m, cp); if (!x) return 4;
    int h = llama_model_n_embd(m); auto b = llama_batch_init(mt, 0, 1); std::vector<double> ts; double chk = 0; size_t tok = 0; for (auto &v : t) tok += v.size();
    std::vector<size_t> o(t.size()); for (size_t i = 0; i < o.size(); i++) o[i] = i;
    std::stable_sort(o.begin(), o.end(), [&](size_t i, size_t j) { return t[i].size() < t[j].size(); });
    for (int r = 0; r <= rep; r++) {
        auto s = std::chrono::steady_clock::now(); chk = 0;
        for (size_t i = 0; i < t.size();) {
            b.n_tokens = 0; int n = 0;
            for (; i < t.size() && n < ms && b.n_tokens + (int)t[o[i]].size() <= mt; i++, n++)
                for (size_t p = 0; p < t[o[i]].size(); p++) { int k = b.n_tokens++; b.token[k] = t[o[i]][p]; b.pos[k] = p; b.n_seq_id[k] = 1; b.seq_id[k][0] = n; b.logits[k] = 1; }
            if (!n) return 5;
            if (auto *mem = llama_get_memory(x)) llama_memory_clear(mem, false);
            if (llama_decode(x, b)) return 6;
            for (int q = 0; q < n; q++) { const float *e = llama_get_embeddings_seq(x, q); if (!e) return 7; double z = 0; for (int d = 0; d < h; d++) z += e[d] * e[d]; chk += e[0] / std::sqrt(z); }
        }
        double ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count(); if (r) ts.push_back(ms_);
    }
    std::sort(ts.begin(), ts.end()); double md = ts[ts.size() / 2];
    printf("%.2f ms/text %.0f tok/s check %.5f\n", md / t.size(), tok / md * 1e3, chk);
}
