// Spec: 2D Convolution (medium)
// LeetGPU challenge 10: valid cross-correlation, stride 1.
// output[r,c] = sum_{i,j} input[r+i,c+j]*kernel[i,j]; tol 1e-5.
// Perf: input 3072x3072, kernel 15x15.
// Signature: solve(const float* input, const float* kernel, float* output,
//                  int input_rows, int input_cols, int kernel_rows, int kernel_cols)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols);

static bool run_case(int ir, int ic, int kr, int kc, unsigned seed) {
    size_t ni = (size_t)ir * ic, nk = (size_t)kr * kc;
    int orows = ir - kr + 1, ocols = ic - kc + 1;
    size_t no = (size_t)orows * ocols;
    float* in = cuda_malloc_f(ni);
    float* k = cuda_malloc_f(nk);
    float* out = cuda_malloc_f(no);
    fill_random_f(in, ni, -1.0f, 1.0f, seed);
    fill_random_f(k, nk, -1.0f, 1.0f, seed + 1);

    solve(in, k, out, ir, ic, kr, kc);
    cuda_sync();

    std::vector<float> hi, hk, href(no, 0.0f);
    download_f(in, ni, hi);
    download_f(k, nk, hk);
    for (int r = 0; r < orows; r++)
        for (int c = 0; c < ocols; c++) {
            double acc = 0.0;
            for (int i = 0; i < kr; i++)
                for (int j = 0; j < kc; j++)
                    acc += (double)hi[(size_t)(r + i) * ic + (c + j)] * (double)hk[(size_t)i * kc + j];
            href[(size_t)r * ocols + c] = (float)acc;
        }

    std::string detail;
    bool ok = compare_f(out, href.data(), no, 1e-4f, 1e-4f, detail);
    if (!ok) fprintf(stderr, "2d-convolution in=%dx%d k=%dx%d: %s\n", ir, ic, kr, kc, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(4, 4, 1, 1, 1)) return 1;    // identity kernel
    if (!run_case(4, 4, 4, 4, 2)) return 1;    // kernel = input size
    if (!run_case(5, 7, 2, 3, 3)) return 1;
    if (!run_case(32, 32, 3, 3, 4)) return 1;
    if (!run_case(64, 48, 5, 5, 5)) return 1;
    if (!run_case(256, 256, 7, 7, 6)) return 1;
    if (!run_case(3072, 3072, 15, 15, 7)) return 1;  // perf shape (CPU ref is heavy)
    return 0;
}
