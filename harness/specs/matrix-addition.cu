// Spec: Matrix Addition (easy)
// LeetGPU challenge 8: C = A + B over N x N float32 matrices.
// Signature: solve(const float* A, const float* B, float* C, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, const float* B, float* C, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 2, 3, 4, 7, 16, 32, 100, 513, 4096};
    for (int N : Ns) {
        size_t n = (size_t)N * N;
        float *A = cuda_malloc_f(n), *B = cuda_malloc_f(n), *C = cuda_malloc_f(n);
        fill_random_f(A, n, -1000.0f, 1000.0f, (unsigned)N);
        fill_random_f(B, n, -1000.0f, 1000.0f, (unsigned)N + 50);

        solve(A, B, C, N);
        cuda_sync();

        std::vector<float> ha, hb;
        download_f(A, n, ha);
        download_f(B, n, hb);
        std::vector<float> ref(n);
        for (size_t i = 0; i < n; i++) ref[i] = ha[i] + hb[i];

        std::string detail;
        if (!compare_f(C, ref.data(), n, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "matrix-addition N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
