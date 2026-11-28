// Spec: Vector Addition (easy)
// LeetGPU challenge 1: C[i] = A[i] + B[i], float32, N up to 25M.
// Signature: solve(const float* A, const float* B, float* C, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, const float* B, float* C, int N);

extern "C" int run_spec() {
    struct Case { int n; float lo, hi; unsigned seed; };
    const Case cases[] = {
        {1, -1000.0f, 1000.0f, 1},           // tail=1
        {2, -1000.0f, 1000.0f, 2},
        {3, -1000.0f, 1000.0f, 3},
        {4, 0.0f, 10.0f, 4},
        {30, 1.0f, 2.0f, 5},                  // non-power-of-two
        {1024, -10.0f, 10.0f, 6},
        {1000, 0.0f, 7.0f, 7},
        {10000, 0.0f, 1.0f, 8},
        {25000000, -1000.0f, 1000.0f, 9},     // perf size
    };

    for (const Case& c : cases) {
        int N = c.n;
        float *A = cuda_malloc_f(N), *B = cuda_malloc_f(N), *C = cuda_malloc_f(N);
        fill_random_f(A, N, c.lo, c.hi, c.seed);
        fill_random_f(B, N, c.lo, c.hi, c.seed + 100);

        solve(A, B, C, N);
        cuda_sync();

        // CPU reference
        std::vector<float> ha, hb, hc(N);
        download_f(A, N, ha);
        download_f(B, N, hb);
        for (int i = 0; i < N; i++) hc[i] = ha[i] + hb[i];

        std::string detail;
        bool ok = compare_f(C, hc.data(), N, 1e-5f, 1e-5f, detail);
        if (!ok) {
            fprintf(stderr, "vector-addition N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
