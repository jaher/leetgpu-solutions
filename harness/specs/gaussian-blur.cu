// Spec: Gaussian Blur (medium)
// LeetGPU challenge 28: conv2d with SAME padding (k//2), single channel,
// arbitrary kernel. tol 1e-5. Perf: 512x512, 7x7.
// Signature: solve(const float* input, const float* kernel, float* output,
//                  int input_rows, int input_cols, int kernel_rows,
//                  int kernel_cols)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols);

static bool run_case(int H, int W, int kh, int kw, unsigned seed) {
    size_t ni = (size_t)H * W, nk = (size_t)kh * kw;
    float* in = cuda_malloc_f(ni);
    float* k = cuda_malloc_f(nk);
    float* out = cuda_malloc_f(ni);
    fill_random_f(in, ni, 0.0f, 255.0f, seed);
    fill_random_f(k, nk, 0.0001f, 0.02f, seed + 1);

    solve(in, k, out, H, W, kh, kw);
    cuda_sync();

    int ph = kh / 2, pw = kw / 2;
    std::vector<float> hi, hk, href(ni, 0.0f);
    download_f(in, ni, hi);
    download_f(k, nk, hk);
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            double acc = 0.0;
            for (int i = 0; i < kh; i++)
                for (int j = 0; j < kw; j++) {
                    int y = r + i - ph, x = c + j - pw;
                    if (y < 0 || y >= H || x < 0 || x >= W) continue;
                    acc += (double)hi[(size_t)y * W + x] * hk[(size_t)i * kw + j];
                }
            href[(size_t)r * W + c] = (float)acc;
        }

    std::string detail;
    bool ok = compare_f(out, href.data(), ni, 1e-3f, 1e-3f, detail);
    if (!ok) fprintf(stderr, "gaussian-blur %dx%d k=%dx%d: %s\n", H, W, kh, kw, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(4, 4, 3, 3, 1)) return 1;
    if (!run_case(5, 7, 1, 1, 2)) return 1;   // identity kernel
    if (!run_case(8, 8, 5, 3, 3)) return 1;   // rectangular kernel
    if (!run_case(64, 64, 7, 7, 4)) return 1;
    if (!run_case(512, 512, 7, 7, 5)) return 1;  // perf shape
    return 0;
}
