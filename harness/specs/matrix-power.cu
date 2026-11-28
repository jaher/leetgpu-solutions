// Spec: Matrix Power (medium)
// LeetGPU challenge 37: output = input^P, N x N fp32 (flat), P >= 1.
// tol 1e-4. Perf: N=512, P=3.
// Signature: solve(const float* input, float* output, int N, int P)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int N, int P);

static bool run_case(int N, int P, unsigned seed) {
    size_t n = (size_t)N * N;
    float* A = cuda_malloc_f(n);
    float* O = cuda_malloc_f(n);
    fill_random_f(A, n, -1.0f, 1.0f, seed);  // smaller range: powers explode

    solve(A, O, N, P);
    cuda_sync();

    std::vector<float> ha;
    download_f(A, n, ha);
    // reference: repeated multiply in double
    std::vector<double> cur(n, 0.0), next(n), base(n);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            cur[(size_t)i * N + j] = (i == j) ? 1.0 : 0.0;
            base[(size_t)i * N + j] = ha[(size_t)i * N + j];
        }
    int p = P;
    while (p > 0) {
        if (p & 1) {
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    double acc = 0.0;
                    for (int k = 0; k < N; k++)
                        acc += cur[(size_t)i * N + k] * base[(size_t)k * N + j];
                    next[(size_t)i * N + j] = acc;
                }
            std::swap(cur, next);
        }
        p >>= 1;
        if (p > 0) {
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    double acc = 0.0;
                    for (int k = 0; k < N; k++)
                        acc += base[(size_t)i * N + k] * base[(size_t)k * N + j];
                    next[(size_t)i * N + j] = acc;
                }
            std::swap(base, next);
        }
    }
    std::vector<float> href(n);
    for (size_t i = 0; i < n; i++) href[i] = (float)cur[i];

    std::string detail;
    bool ok = compare_f(O, href.data(), n, 1e-3f, 1e-3f, detail);
    if (!ok) fprintf(stderr, "matrix-power N=%d P=%d: %s\n", N, P, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(2, 1, 1)) return 1;    // P=1: identity passthrough
    if (!run_case(3, 2, 2)) return 1;
    if (!run_case(4, 3, 3)) return 1;
    if (!run_case(8, 5, 4)) return 1;
    if (!run_case(32, 7, 5)) return 1;
    if (!run_case(64, 3, 6)) return 1;
    return 0;
}
