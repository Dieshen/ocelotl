// Q8_0 x Q8_0 reference from the official llama.cpp b11606 CPU release DLL:
// load ggml-cpu-<variant>.dll, quantize activation rows with its own
// from_float (quantize_row_q8_0) and dot them with its own vec_dot
// (ggml_vec_dot_q8_0_q8_0). Writes the quantized activation blocks and the
// dot products (f32 bits).
//
// Usage: ggml_q8_0_pin <dll dir> <variant dll> <input.bin> <output.bin>
// input:  int32 n_in, int32 n_out, int32 n_act, weights (n_out*n_in/32*34 bytes),
//         activations (n_act*n_in f32)
// output: quantized activations (n_act*n_in/32*34 bytes), then
//         n_act*n_out f32 results, row-major [act][out]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

typedef void (*from_float_t)(const float *x, void *y, int64_t k);
typedef void (*vec_dot_t)(int n, float *s, size_t bs, const void *x, size_t bx,
                          const void *y, size_t by, int nrc);
struct traits {
    from_float_t from_float;
    vec_dot_t vec_dot;
    int vec_dot_type;
    int64_t nrows;
};
typedef const struct traits *(*get_traits_t)(int type);
typedef void (*cpu_init_t)(void);

int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage\n"); return 2; }
    if (!SetDllDirectoryA(argv[1])) { fprintf(stderr, "SetDllDirectory failed\n"); return 1; }
    char path[1024];
    snprintf(path, sizeof path, "%s\\%s", argv[1], argv[2]);
    HMODULE dll = LoadLibraryA(path);
    if (!dll) { fprintf(stderr, "LoadLibrary %s failed (%lu)\n", path, GetLastError()); return 1; }
    cpu_init_t cpu_init = (cpu_init_t)GetProcAddress(dll, "ggml_cpu_init");
    get_traits_t get = (get_traits_t)GetProcAddress(dll, "ggml_get_type_traits_cpu");
    if (!cpu_init || !get) { fprintf(stderr, "missing exports\n"); return 1; }
    cpu_init();
    const struct traits *t = get(8 /* GGML_TYPE_Q8_0 */);
    if (!t || !t->from_float || !t->vec_dot || t->vec_dot_type != 8) {
        fprintf(stderr, "Q8_0 traits unexpected (vec_dot_type %d)\n", t ? t->vec_dot_type : -1);
        return 1;
    }

    FILE *in = fopen(argv[3], "rb");
    int32_t n_in, n_out, n_act;
    if (!in || fread(&n_in, 4, 1, in) != 1 || fread(&n_out, 4, 1, in) != 1 || fread(&n_act, 4, 1, in) != 1) {
        fprintf(stderr, "bad input\n"); return 1;
    }
    size_t row_bytes = (size_t)n_in / 32 * 34;
    uint8_t *w = malloc(row_bytes * n_out);
    float *x = malloc(sizeof(float) * n_in * n_act);
    uint8_t *xq = malloc(row_bytes * n_act);
    float *res = malloc(sizeof(float) * n_out * n_act);
    if (fread(w, 1, row_bytes * n_out, in) != row_bytes * n_out ||
        fread(x, sizeof(float), (size_t)n_in * n_act, in) != (size_t)n_in * n_act) {
        fprintf(stderr, "short input\n"); return 1;
    }
    fclose(in);
    for (int a = 0; a < n_act; a++) {
        t->from_float(x + (size_t)a * n_in, xq + row_bytes * a, n_in);
        for (int o = 0; o < n_out; o++) {
            t->vec_dot(n_in, &res[a * n_out + o], 0, w + row_bytes * o, 0, xq + row_bytes * a, 0, 1);
        }
    }
    FILE *out = fopen(argv[4], "wb");
    fwrite(xq, 1, row_bytes * n_act, out);
    fwrite(res, sizeof(float), (size_t)n_out * n_act, out);
    fclose(out);
    printf("ok: %d act rows x %d outputs x %d inputs via %s\n", n_act, n_out, n_in, argv[2]);
    return 0;
}
