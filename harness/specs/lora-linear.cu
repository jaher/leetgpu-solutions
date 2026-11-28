// Spec: LoRA Linear (medium)
// LeetGPU challenge 85: out = x·W^T + lora_scale·(x·A^T)·B^T. tol 1e-4.
// Perf: batch=256, d_in=d_out=4096, rank=64, lora_scale=0.015625.
// Signature: solve(const float* x, const float* W, const float* A,
//                  const float* B, float* output, int batch, int d_in,
//                  int d_out, int rank, float lora_scale)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      float* output, int batch, int d_in, int d_out, int rank,
                      float lora_scale);

static bool run_case(int batch, int din, int dout, int rank, float scale, unsigned seed) {
    size_t nx = (size_t)batch * din, nw = (size_t)dout * din, na = (size_t)rank * din,
           nb = (size_t)dout * rank, no = (size_t)batch * dout;
    float* X = cuda_malloc_f(nx);
    float* W = cuda_malloc_f(nw);
    float* A = cuda_malloc_f(na);
    float* Bm = cuda_malloc_f(nb);
    float* O = cuda_malloc_f(no);
    fill_random_f(X, nx, -1.0f, 1.0f, seed);
    fill_random_f(W, nw, -0.1f, 0.1f, seed + 1);
    fill_random_f(A, na, -0.1f, 0.1f, seed + 2);
    fill_random_f(Bm, nb, -0.1f, 0.1f, seed + 3);

    solve(X, W, A, Bm, O, batch, din, dout, rank, scale);
    cuda_sync();

    std::vector<float> hx, hw, ha, hb, href(no, 0.0f);
    download_f(X, nx, hx);
    download_f(W, nw, hw);
    download_f(A, na, ha);
    download_f(Bm, nb, hb);
    for (int b = 0; b < batch; b++)
        for (int o = 0; o < dout; o++) {
            double acc = 0.0;
            for (int k = 0; k < din; k++)
                acc += (double)hx[(size_t)b * din + k] * hw[(size_t)o * din + k];
            // lora path
            double hid = 0.0;
            for (int r = 0; r < rank; r++)
                hid += (double)hx[(size_t)b * din + r * 0] * 0;  // placeholder
            (void)hid;
            double lora = 0.0;
            for (int r = 0; r < rank; r++) {
                double h = 0.0;
                for (int k = 0; k < din; k++)
                    h += (double)hx[(size_t)b * din + k] * ha[(size_t)r * din + k];
                lora += h * hb[(size_t)o * rank + r];
            }
            href[(size_t)b * dout + o] = (float)(acc + scale * lora);
        }

    std::string detail;
    bool ok = compare_f(O, href.data(), no, 1e-3f, 1e-3f, detail);
    if (!ok)
        fprintf(stderr, "lora %dx%dx%dx%d: %s\n", batch, din, dout, rank, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 4, 4, 1, 0.5f, 1)) return 1;
    if (!run_case(2, 8, 8, 2, 0.5f, 2)) return 1;
    if (!run_case(4, 16, 16, 1, 0.5f, 3)) return 1;
    if (!run_case(16, 64, 64, 8, 0.5f, 4)) return 1;
    if (!run_case(32, 128, 64, 16, 0.5f, 5)) return 1;
    if (!run_case(256, 4096, 4096, 64, 0.015625f, 6)) return 1;  // perf shape
    return 0;
}
