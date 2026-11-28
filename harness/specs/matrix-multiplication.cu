// Spec: Matrix Multiplication (easy)
// LeetGPU challenge 2: C(M,K) = A(M,N) * B(N,K), row-major, float32.
// Signature: solve(const float* A, const float* B, float* C, int M, int N, int K)
#include "../spec.h"
#include <cstdio>
#include <cstdlib>
#include <string>

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K);

static void ref_matmul(const std::vector<float>& A, const std::vector<float>& B,
                       std::vector<float>& C, int M, int N, int K) {
    C.assign((size_t)M * K, 0.0f);
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            float acc = 0.0f;
            for (int j = 0; j < N; j++) acc += A[(size_t)i * N + j] * B[(size_t)j * K + k];
            C[(size_t)i * K + k] = acc;
        }
}

extern "C" int run_spec() {
    struct Case { int M, N, K; };
    const Case cases[] = {
        {2, 2, 2}, {1, 3, 1}, {3, 3, 3}, {2, 3, 1},
        {4, 4, 4}, {8, 6, 10}, {16, 12, 20}, {32, 8, 16}, {8, 16, 32},
        {1, 1, 1}, {1, 5, 3}, {5, 3, 1},
        {64, 48, 80}, {128, 64, 96},
    };

    for (const Case& c : cases) {
        size_t na = (size_t)c.M * c.N, nb = (size_t)c.N * c.K, nc = (size_t)c.M * c.K;
        float *A = cuda_malloc_f(na), *B = cuda_malloc_f(nb), *C = cuda_malloc_f(nc);
        fill_random_f(A, na, -10.0f, 10.0f, (unsigned)(c.M * 7 + c.N * 13 + c.K));
        fill_random_f(B, nb, -10.0f, 10.0f, (unsigned)(c.M * 3 + c.N * 5 + c.K * 11));

        solve(A, B, C, c.M, c.N, c.K);
        cuda_sync();

        std::vector<float> ha, hb, hc;
        download_f(A, na, ha);
        download_f(B, nb, hb);
        ref_matmul(ha, hb, hc, c.M, c.N, c.K);

        std::string detail;
        if (!compare_f(C, hc.data(), nc, 1e-4f, 1e-4f, detail)) {
            fprintf(stderr, "matrix-multiplication %dx%dx%d: %s\n", c.M, c.N, c.K, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }

    // Big case: matches the perf-test shape (8192x6144x4096 would be slow on CPU;
    // use a reduced but still large case to validate indexing at scale).
    {
        int M = 512, N = 384, K = 256;
        size_t na = (size_t)M * N, nb = (size_t)N * K, nc = (size_t)M * K;
        float *A = cuda_malloc_f(na), *B = cuda_malloc_f(nb), *C = cuda_malloc_f(nc);
        fill_random_f(A, na, -10.0f, 10.0f, 777);
        fill_random_f(B, nb, -10.0f, 10.0f, 778);
        solve(A, B, C, M, N, K);
        cuda_sync();
        std::vector<float> ha, hb, hc;
        download_f(A, na, ha);
        download_f(B, nb, hb);
        ref_matmul(ha, hb, hc, M, N, K);
        std::string detail;
        if (!compare_f(C, hc.data(), nc, 1e-3f, 1e-3f, detail)) {
            fprintf(stderr, "matrix-multiplication big: %s\n", detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
