// NEOX RoPE through the official release CPU backend: a real ggml_rope_ext
// graph, ext_factor 0, attn_factor 1, freq_scale 1 (Gemma4's settings).
// Usage: ggml_rope_pin <dll dir> <variant dll> <input.bin> <threads> <out.bin>
// input:  int32 head_dim, n_head, n_tokens, has_ff; f32 freq_base;
//         f32 ff[head_dim/2] if has_ff; int32 pos[n_tokens]; f32 x[n_tokens][n_head][head_dim]
// output: f32 y in the same layout
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "ggml.h"

typedef struct ggml_context *(*init_t)(struct ggml_init_params);
typedef struct ggml_tensor *(*new1d_t)(struct ggml_context *, enum ggml_type, int64_t);
typedef struct ggml_tensor *(*new3d_t)(struct ggml_context *, enum ggml_type, int64_t, int64_t, int64_t);
typedef struct ggml_tensor *(*rope_t)(struct ggml_context *, struct ggml_tensor *, struct ggml_tensor *, struct ggml_tensor *,
                                      int, int, int, float, float, float, float, float, float);
typedef struct ggml_cgraph *(*newgraph_t)(struct ggml_context *);
typedef void (*expand_t)(struct ggml_cgraph *, struct ggml_tensor *);
typedef enum ggml_status (*compute_t)(struct ggml_context *, struct ggml_cgraph *, int);
typedef void (*cpu_init_t)(void);

#define LOAD(mod, type, name) type name = (type)GetProcAddress(mod, #name); \
    if (!name) { fprintf(stderr, "missing %s\n", #name); return 1; }

int main(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "usage\n"); return 2; }
    SetDllDirectoryA(argv[1]);
    char path[1024];
    snprintf(path, sizeof path, "%s\\ggml-base.dll", argv[1]);
    HMODULE base = LoadLibraryA(path);
    snprintf(path, sizeof path, "%s\\%s", argv[1], argv[2]);
    HMODULE cpu = LoadLibraryA(path);
    if (!base || !cpu) { fprintf(stderr, "LoadLibrary failed\n"); return 1; }
    LOAD(base, init_t, ggml_init) LOAD(base, new1d_t, ggml_new_tensor_1d) LOAD(base, new3d_t, ggml_new_tensor_3d)
    LOAD(base, rope_t, ggml_rope_ext) LOAD(base, newgraph_t, ggml_new_graph)
    LOAD(base, expand_t, ggml_build_forward_expand)
    LOAD(cpu, compute_t, ggml_graph_compute_with_ctx) LOAD(cpu, cpu_init_t, ggml_cpu_init)
    ggml_cpu_init();
    FILE *in = fopen(argv[3], "rb");
    int32_t hd, nh, nt, has_ff; float base_f;
    fread(&hd, 4, 1, in); fread(&nh, 4, 1, in); fread(&nt, 4, 1, in); fread(&has_ff, 4, 1, in); fread(&base_f, 4, 1, in);
    struct ggml_init_params params = { 256u << 20, NULL, false };
    struct ggml_context *ctx = ggml_init(params);
    struct ggml_tensor *ff = NULL;
    if (has_ff) { ff = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd / 2); fread(ff->data, 4, hd / 2, in); }
    struct ggml_tensor *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
    fread(pos->data, 4, nt, in);
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, nh, nt);
    if (fread(x->data, 4, (size_t)hd * nh * nt, in) != (size_t)hd * nh * nt) { fprintf(stderr, "short input\n"); return 1; }
    fclose(in);
    struct ggml_tensor *y = ggml_rope_ext(ctx, x, pos, ff, hd, 2 /* GGML_ROPE_TYPE_NEOX */, 0, base_f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    if (ggml_graph_compute_with_ctx(ctx, gf, atoi(argv[4])) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute\n"); return 1; }
    FILE *out = fopen(argv[5], "wb");
    fwrite(y->data, 4, (size_t)hd * nh * nt, out);
    fclose(out);
    printf("ok: rope %d x %d x %d ff=%d base=%g\n", hd, nh, nt, has_ff, base_f);
    return 0;
}
