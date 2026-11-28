// Spec: Dot Product (medium)
// LeetGPU challenge 17: result[0] = sum A[i]*B[i], fp32. tol 1e-5.
// Perf: N=4194304, values [-1, 1). Buffer pre-zeroed (platform convention).
// Signature: solve(const float* A, const float* B, float* result, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, const float* B, float* result, int N);

extern "C" int run_spec() {
    struct Case { int N; float lo, hi; };
    const Case cases[] = {
        {1, -10.0f, 10.0f}, {4, -10.0f, 10.0f}, {1024, 0.0f, 1.0f}, {10000, -1.0f, 1.0f},
        {4194304, -1.0f, 1.0f}, {1000000, -1000.0f, 1000.0f},
    };
    for (const Case& c : cases) {
        float *A = cuda_malloc_f(c.N), *B = cuda_malloc_f(c.N), *R = cuda_malloc_f(1);
        fill_random_f(A, c.N, c.lo, c.hi, (unsigned)c.N);
        fill_random_f(B, c.N, c.lo, c.hi, (unsigned)c.N + 100);
        float zero = 0.0f;
        cuda_memcpy_h2d(R, &zero, 4);

        solve(A, B, R, c.N);
        cuda_sync();

        std::vector<float> ha, hb;
        download_f(A, c.N, ha);
        download_f(B, c.N, hb);
        double acc = 0.0;
        for (int i = 0; i < c.N; i++) acc += (double)ha[i] * hb[i];
        float ref = (float)acc;

        std::string detail;
        float tol = 1e-4f + 1e-4f * fabsf(ref);
        if (!compare_f(R, &ref, 1, tol, 1e-4f, detail)) {
            fprintf(stderr, "dot-product N=%d: %s\n", c.N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
