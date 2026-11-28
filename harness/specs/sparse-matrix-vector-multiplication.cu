// Spec: Sparse Matrix-Vector Multiplication (medium)
// LeetGPU challenge 18: y = A·x where A is a DENSE M*N row-major buffer
// (nnz informational). tol 1e-3. Perf: M=1000, N=10000, nnz=3.5M.
// Signature: solve(const float* A, const float* x, float* y, int M, int N,
//                  int nnz)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz);

static bool run_case(int M, int N, int nnz_hint, unsigned seed, bool sparsify) {
    size_t na = (size_t)M * N;
    float *A = cuda_malloc_f(na), *x = cuda_malloc_f(N), *y = cuda_malloc_f(M);
    fill_random_f(A, na, -10.0f, 10.0f, seed);
    if (sparsify) {
        // zero ~65% of entries to mimic the perf-test density
        std::vector<float> h(na);
        download_f(A, na, h);
        unsigned s = seed * 7919;
        for (size_t i = 0; i < na; i++) {
            s = s * 1103515245u + 12345u;
            if (((s >> 16) % 100) < 65) h[i] = 0.0f;
        }
        upload_f(A, h);
    }
    fill_random_f(x, N, -5.0f, 5.0f, seed + 1);

    solve(A, x, y, M, N, nnz_hint);
    cuda_sync();

    std::vector<float> ha, hx, href(M, 0.0f);
    download_f(A, na, ha);
    download_f(x, N, hx);
    for (int m = 0; m < M; m++) {
        double acc = 0.0;
        for (int n = 0; n < N; n++)
            acc += (double)ha[(size_t)m * N + n] * hx[n];
        href[m] = (float)acc;
    }

    std::string detail;
    bool ok = compare_f(y, href.data(), M, 1e-3f, 1e-3f, detail);
    if (!ok) fprintf(stderr, "spmv %dx%d: %s\n", M, N, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(3, 4, 5, 1, false)) return 1;   // example shape
    if (!run_case(2, 2, 4, 2, false)) return 1;   // dense 2x2
    if (!run_case(3, 3, 3, 3, false)) return 1;
    if (!run_case(2, 3, 2, 4, false)) return 1;
    if (!run_case(64, 128, 3000, 5, true)) return 1;
    if (!run_case(1000, 10000, 3500000, 6, true)) return 1;  // perf shape
    return 0;
}
