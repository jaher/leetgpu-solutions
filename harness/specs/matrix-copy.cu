// Spec: Matrix Copy (easy)
// LeetGPU challenge 31: B = A over N x N float32.
// Signature: solve(const float* A, float* B, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, float* B, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 2, 3, 16, 100, 511, 4096};
    for (int N : Ns) {
        size_t n = (size_t)N * N;
        float *A = cuda_malloc_f(n), *B = cuda_malloc_f(n);
        fill_random_f(A, n, -1000.0f, 1000.0f, (unsigned)N);

        solve(A, B, N);
        cuda_sync();

        std::vector<float> h;
        download_f(A, n, h);
        std::string detail;
        if (!compare_f(B, h.data(), n, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "matrix-copy N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
