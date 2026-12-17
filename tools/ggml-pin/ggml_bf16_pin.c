// BF16 x f32 product through the official release CPU backend: the DLL's own
// BF16 from_float on the activations, and a real ggml_mul_mat graph.
// Usage: ggml_bf16_pin <dll dir> <variant dll> <input.bin> <threads> <out.bin>
// input:  int32 n_in, n_out, n_act; weights n_out*n_in bf16; activations n_act*n_in f32
// output: activations as bf16 (n_act*n_in u16), then n_act*n_out f32 [act][out]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "ggml.h"

typedef struct ggml_context *(*init_t)(struct ggml_init_params);
typedef struct ggml_tensor *(*new2d_t)(struct ggml_context *, enum ggml_type, int64_t, int64_t);
typedef struct ggml_tensor *(*mulmat_t)(struct ggml_context *, struct ggml_tensor *, struct ggml_tensor *);
typedef struct ggml_cgraph *(*newgraph_t)(struct ggml_context *);
typedef void (*expand_t)(struct ggml_cgraph *, struct ggml_tensor *);
typedef enum ggml_status (*compute_t)(struct ggml_context *, struct ggml_cgraph *, int);
typedef void (*cpu_init_t)(void);
typedef void (*from_float_t)(const float *, void *, int64_t);
struct traits { from_float_t from_float; void *vec_dot; int vec_dot_type; int64_t nrows; };
typedef const struct traits *(*get_traits_t)(int);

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
    LOAD(base, init_t, ggml_init) LOAD(base, new2d_t, ggml_new_tensor_2d)
    LOAD(base, mulmat_t, ggml_mul_mat) LOAD(base, newgraph_t, ggml_new_graph)
    LOAD(base, expand_t, ggml_build_forward_expand)
    LOAD(cpu, compute_t, ggml_graph_compute_with_ctx) LOAD(cpu, cpu_init_t, ggml_cpu_init)
    LOAD(cpu, get_traits_t, ggml_get_type_traits_cpu)
    ggml_cpu_init();
    const struct traits *t = ggml_get_type_traits_cpu(GGML_TYPE_BF16);
    if (!t || !t->from_float || t->vec_dot_type != GGML_TYPE_BF16) { fprintf(stderr, "BF16 traits unexpected\n"); return 1; }

    FILE *in = fopen(argv[3], "rb");
    int32_t n_in, n_out, n_act;
    fread(&n_in, 4, 1, in); fread(&n_out, 4, 1, in); fread(&n_act, 4, 1, in);
    struct ggml_init_params params = { 512u << 20, NULL, false };
    struct ggml_context *ctx = ggml_init(params);
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n_in, n_out);
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, n_act);
    if (fread(w->data, 2, (size_t)n_in * n_out, in) != (size_t)n_in * n_out ||
        fread(x->data, 4, (size_t)n_in * n_act, in) != (size_t)n_in * n_act) { fprintf(stderr, "short input\n"); return 1; }
    fclose(in);
    uint16_t *xb = malloc(2 * (size_t)n_in * n_act);
    t->from_float((const float *)x->data, xb, (int64_t)n_in * n_act);
    struct ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    if (ggml_graph_compute_with_ctx(ctx, gf, atoi(argv[4])) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute\n"); return 1; }
    FILE *out = fopen(argv[5], "wb");
    fwrite(xb, 2, (size_t)n_in * n_act, out);
    fwrite(y->data, 4, (size_t)n_out * n_act, out);
    fclose(out);
    printf("ok: bf16 mul_mat %d x %d x %d, %s threads\n", n_act, n_out, n_in, argv[4]);
    return 0;
}
