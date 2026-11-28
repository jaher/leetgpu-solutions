// Spec: Sigmoid Activation (easy)
// LeetGPU challenge 68: Y = 1/(1+exp(-X)), float32, N up to 50M.
// Signature: solve(const float* X, float* Y, int N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* X, float* Y, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 4, 16, 255, 1024, 10000, 50000000};
    for (int N : Ns) {
        float *X = cuda_malloc_f(N), *Y = cuda_malloc_f(N);
        fill_random_f(X, N, -10.0f, 10.0f, (unsigned)N);

        solve(X, Y, N);
        cuda_sync();

        std::vector<float> h, ref(N);
        download_f(X, N, h);
        for (int i = 0; i < N; i++) ref[i] = 1.0f / (1.0f + expf(-h[i]));

        std::string detail;
        if (!compare_f(Y, ref.data(), N, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "sigmoid N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    // extreme magnitudes
    {
        const int N = 8;
        float* X = cuda_malloc_f(N);
        float* Y = cuda_malloc_f(N);
        float vals[N] = {1000.0f, -1000.0f, 100.0f, -100.0f, 0.0f, 20.0f, -20.0f, 50.0f};
        cuda_memcpy_h2d(X, vals, N * sizeof(float));
        solve(X, Y, N);
        cuda_sync();
        std::vector<float> ref(N);
        for (int i = 0; i < N; i++) ref[i] = 1.0f / (1.0f + expf(-vals[i]));
        std::string detail;
        if (!compare_f(Y, ref.data(), N, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "sigmoid extreme: %s\n", detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
