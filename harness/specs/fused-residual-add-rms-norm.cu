// Spec: Fused Residual Add and RMS Norm (medium)
// LeetGPU challenge 83: z=x+residual; out = z/sqrt(mean(z^2)+eps)*weight.
// Per-row over C. tol 1e-5. Perf: N=4096, C=4096.
// Signature: solve(const float* x, const float* residual, const float* weight,
//                  float* out, int N, int C, float eps)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* x, const float* residual, const float* weight, float* out,
                      int N, int C, float eps);

extern "C" int run_spec() {
    struct Case { int N, C; unsigned seed; bool zero_x; bool zero_r; bool neg; };
    const Case cases[] = {
        {1, 1, 1, false, false, false}, {1, 4, 2, false, false, false},
        {2, 4, 3, true, false, false},  {4, 4, 4, false, true, false},
        {4, 8, 5, false, false, true},  {16, 64, 6, false, false, false},
        {32, 256, 7, false, false, false}, {512, 4096, 8, false, false, false},
    };
    for (const Case& c : cases) {
        size_t n = (size_t)c.N * c.C;
        float* X = cuda_malloc_f(n);
        float* R = cuda_malloc_f(n);
        float* Wd = cuda_malloc_f(c.C);
        float* O = cuda_malloc_f(n);
        fill_random_f(X, n, c.zero_x ? 0.0f : (c.neg ? -10.0f : 0.0f),
                      c.zero_x ? 0.0f : (c.neg ? -1.0f : 10.0f), c.seed);
        if (c.zero_x) {
            std::vector<float> z(n, 0.0f);
            upload_f(X, z);
        }
        fill_random_f(R, n, c.zero_r ? 0.0f : -10.0f, c.zero_r ? 0.0f : 10.0f, c.seed + 1);
        if (c.zero_r) {
            std::vector<float> z(n, 0.0f);
            upload_f(R, z);
        }
        fill_random_f(Wd, c.C, 0.5f, 2.0f, c.seed + 2);

        solve(X, R, Wd, O, c.N, c.C, 1e-5f);
        cuda_sync();

        std::vector<float> hx, hr, hw, href(n, 0.0f);
        download_f(X, n, hx);
        download_f(R, n, hr);
        download_f(Wd, c.C, hw);
        for (int i = 0; i < c.N; i++) {
            double s2 = 0.0;
            for (int j = 0; j < c.C; j++) {
                double z = hx[(size_t)i * c.C + j] + hr[(size_t)i * c.C + j];
                s2 += z * z;
            }
            double inv = 1.0 / sqrt(s2 / c.C + 1e-5);
            for (int j = 0; j < c.C; j++) {
                double z = hx[(size_t)i * c.C + j] + hr[(size_t)i * c.C + j];
                href[(size_t)i * c.C + j] = (float)(z * inv * hw[j]);
            }
        }

        std::string detail;
        bool ok = compare_f(O, href.data(), n, 1e-4f, 1e-4f, detail);
        if (!ok) fprintf(stderr, "fused-rms N=%d C=%d: %s\n", c.N, c.C, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
