// Spec: Mean Squared Error (medium)
// LeetGPU challenge 27: mse[0] = mean((pred-target)^2), fp32.
// tol atol 1e-5, rtol 1e-4. Perf: N=50M, values [-1000, 1000).
// Signature: solve(const float* predictions, const float* targets,
//                  float* mse, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* predictions, const float* targets, float* mse, int N);

extern "C" int run_spec() {
    struct Case { int N; float lo, hi; };
    const Case cases[] = {
        {1, -10.0f, 10.0f}, {4, -10.0f, 10.0f}, {1000, -100.0f, 100.0f},
        {4194304, -1000.0f, 1000.0f}, {50000000, -1000.0f, 1000.0f},
    };
    for (const Case& c : cases) {
        float *P = cuda_malloc_f(c.N), *T = cuda_malloc_f(c.N), *R = cuda_malloc_f(1);
        fill_random_f(P, c.N, c.lo, c.hi, (unsigned)c.N);
        fill_random_f(T, c.N, c.lo, c.hi, (unsigned)c.N + 55);
        float zero = 0.0f;
        cuda_memcpy_h2d(R, &zero, 4);

        solve(P, T, R, c.N);
        cuda_sync();

        std::vector<float> hp, ht;
        download_f(P, c.N, hp);
        download_f(T, c.N, ht);
        double acc = 0.0;
        for (int i = 0; i < c.N; i++) {
            double d = (double)hp[i] - ht[i];
            acc += d * d;
        }
        float ref = (float)(acc / c.N);

        std::string detail;
        float tol = 1e-5f + 1e-4f * fabsf(ref);
        if (!compare_f(R, &ref, 1, tol, 1e-4f, detail)) {
            fprintf(stderr, "mse N=%d: %s\n", c.N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
