// Spec: GELU Activation (easy)
// LeetGPU challenge 124: exact GELU 0.5*x*(1+erf(x/sqrt(2))), N up to 50M.
// Signature: solve(const float* X, float* Y, int N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* X, float* Y, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 4, 16, 255, 10000, 50000000};
    for (int N : Ns) {
        float *X = cuda_malloc_f(N), *Y = cuda_malloc_f(N);
        fill_random_f(X, N, -10.0f, 10.0f, (unsigned)N);

        solve(X, Y, N);
        cuda_sync();

        std::vector<float> h, ref(N);
        download_f(X, N, h);
        for (int i = 0; i < N; i++)
            ref[i] = (float)(0.5 * h[i] * (1.0 + erf(h[i] / sqrt(2.0))));

        std::string detail;
        if (!compare_f(Y, ref.data(), N, 1e-4f, 1e-4f, detail)) {
            fprintf(stderr, "gelu N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    // extreme magnitudes
    {
        const int N = 8;
        float* X = cuda_malloc_f(N);
        float* Y = cuda_malloc_f(N);
        float vals[N] = {0.0f, 1.0f, -1.0f, 2.0f, 10.0f, -10.0f, 50.0f, -50.0f};
        cuda_memcpy_h2d(X, vals, N * sizeof(float));
        solve(X, Y, N);
        cuda_sync();
        std::vector<float> ref(N);
        for (int i = 0; i < N; i++)
            ref[i] = (float)(0.5 * vals[i] * (1.0 + erf(vals[i] / sqrt(2.0))));
        std::string detail;
        if (!compare_f(Y, ref.data(), N, 1e-4f, 1e-4f, detail)) {
            fprintf(stderr, "gelu extreme: %s\n", detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
