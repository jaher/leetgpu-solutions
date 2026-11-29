// Spec: Sparse x dense matmul (medium)
// LeetGPU challenge 75: C = A·B, A dense-stored with 60-70% zeros, nnz given.
// Tolerance 1e-4 (fp32 accumulation, K up to 8192).
// Perf: M=4096, N=2048, K=512.
// Signature: solve(A, B, C, M, N, K, nnz)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K, int nnz);

static bool run_case(const std::vector<float>& A, const std::vector<float>& B,
                     int M, int N, int K, int nnz, const char* tag) {
    int* d_A = (int*)cuda_malloc_f((size_t)M * N);
    int* d_B = (int*)cuda_malloc_f((size_t)N * K);
    int* d_C = (int*)cuda_malloc_f((size_t)M * K);
    std::vector<float> g((size_t)M * K, 777.0f);
    cuda_memcpy_h2d(d_C, g.data(), (size_t)M * K * 4);
    cuda_memcpy_h2d(d_A, A.data(), (size_t)M * N * 4);
    cuda_memcpy_h2d(d_B, B.data(), (size_t)N * K * 4);
    solve((float*)d_A, (float*)d_B, (float*)d_C, M, N, K, nnz);
    cuda_sync();
    std::vector<float> got((size_t)M * K);
    cuda_memcpy_d2h(got.data(), d_C, (size_t)M * K * 4);
    // reference: C[i][j] = sum_k A[i][k]*B[k][j]
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            double acc = 0;
            for (int k = 0; k < N; k++)
                if (A[(size_t)i * N + k] != 0.0f) acc += (double)A[(size_t)i * N + k] * B[(size_t)k * K + j];
            float r = (float)acc;
            float df = fabsf(got[(size_t)i * K + j] - r);
            if (df > 5e-3f + 1e-5f * fabsf(r)) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
        }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d N=%d K=%d: %s", tag, M, N, K, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(73);
    std::uniform_real_distribution<float> vd(-10.0f, 10.0f);

    // statement example
    {
        std::vector<float> A = {2, 0, 0, 1, 0, 3, 0, 0, 0, 0, 4, 0};
        std::vector<float> B = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<float> want = {9, 12, 9, 12, 20, 24};
        int* d_A = (int*)cuda_malloc_f(12); int* d_B = (int*)cuda_malloc_f(8);
        int* d_C = (int*)cuda_malloc_f(6);
        std::vector<float> g6(6, 777.0f);
        cuda_memcpy_h2d(d_C, g6.data(), 24);
        cuda_memcpy_h2d(d_A, A.data(), 48); cuda_memcpy_h2d(d_B, B.data(), 32);
        solve((float*)d_A, (float*)d_B, (float*)d_C, 3, 4, 2, 4);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), d_C, 24);
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (fabsf(got[i] - want[i]) > 5e-3f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // fully dense (0% sparse)
    {
        int M = 4, N = 8, K = 6;
        std::vector<float> A((size_t)M * N), B((size_t)N * K);
        for (auto& v : A) v = vd(rng);
        for (auto& v : B) v = vd(rng);
        if (!run_case(A, B, M, N, K, M * N, "dense")) return 1;
    }
    // 70% sparse random
    {
        int M = 64, N = 128, K = 32;
        std::vector<float> A((size_t)M * N, 0.0f), B((size_t)N * K);
        for (auto& v : A) if (rng() % 100 < 30) v = vd(rng);
        for (auto& v : B) v = vd(rng);
        int nnz = 0;
        for (auto v : A) if (v != 0) nnz++;
        if (!run_case(A, B, M, N, K, nnz, "70pct")) return 1;
    }
    // all-zero A (nnz=0)
    {
        int M = 3, N = 5, K = 4;
        std::vector<float> A((size_t)M * N, 0.0f), B((size_t)N * K);
        for (auto& v : B) v = vd(rng);
        if (!run_case(A, B, M, N, K, 0, "all-zero")) return 1;
    }
    // odd sizes
    {
        int M = 5, N = 7, K = 3;
        std::vector<float> A((size_t)M * N, 0.0f), B((size_t)N * K);
        for (auto& v : A) if (rng() % 100 < 40) v = vd(rng);
        for (auto& v : B) v = vd(rng);
        int nnz = 0;
        for (auto v : A) if (v != 0) nnz++;
        if (!run_case(A, B, M, N, K, nnz, "odd")) return 1;
    }
    // perf shape
    {
        int M = 4096, N = 2048, K = 512;
        std::vector<float> A((size_t)M * N, 0.0f), B((size_t)N * K);
        for (auto& v : A) if (rng() % 100 < 33) v = vd(rng);
        for (auto& v : B) v = vd(rng);
        int nnz = 0;
        for (auto v : A) if (v != 0) nnz++;
        if (!run_case(A, B, M, N, K, nnz, "perf-shape")) return 1;
    }
    printf("sparse-matrix-dense-matmul: all ok\n");
    return 0;
}
