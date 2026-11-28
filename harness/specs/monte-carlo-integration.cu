// Spec: Monte Carlo Integration (medium)
// LeetGPU challenge 35: result = (b-a) * mean(y_samples). tol 0.01/0.01.
// Perf: N=10M, y in [-1000,1000), a=-10, b=10.
// Signature: solve(const float* y_samples, float* result, float a, float b,
//                  int n_samples)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* y_samples, float* result, float a, float b, int n_samples);

extern "C" int run_spec() {
    struct Case { int N; float a, b; float lo, hi; };
    const Case cases[] = {
        {1, 0.0f, 1.0f, 0.0f, 1.0f},
        {4, -10.0f, 10.0f, -1.0f, 1.0f},
        {1000, 0.0f, 2.0f, -5.0f, 5.0f},
        {10000000, -10.0f, 10.0f, -1000.0f, 1000.0f},
    };
    for (const Case& c : cases) {
        float* Y = cuda_malloc_f(c.N);
        float* R = cuda_malloc_f(1);
        fill_random_f(Y, c.N, c.lo, c.hi, (unsigned)c.N);
        float zero = 0.0f;
        cuda_memcpy_h2d(R, &zero, 4);

        solve(Y, R, c.a, c.b, c.N);
        cuda_sync();

        std::vector<float> h;
        download_f(Y, c.N, h);
        double acc = 0.0;
        for (float v : h) acc += v;
        float ref = (float)((c.b - c.a) * acc / c.N);

        std::string detail;
        float tol = 0.01f + 0.01f * fabsf(ref);
        if (!compare_f(R, &ref, 1, tol, 0.01f, detail)) {
            fprintf(stderr, "monte-carlo N=%d: %s\n", c.N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
