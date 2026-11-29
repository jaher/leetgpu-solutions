// Edge-case tests: matrix-multiplication (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/matrix-multiplication.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "matrix-multiplication: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // 1x1x1; K=1 (outer product); M or N = 1 (vector); prime dims
    {
        std::mt19937 rng(131);
        std::uniform_real_distribution<float> u(-2.f, 2.f);
        // layout per spec: C(M,K) = A(M,N)·B(N,K)
        auto run = [&](int M, int N, int K) {
            std::vector<float> A((size_t)M * N), B((size_t)N * K), want((size_t)M * K, 0.f);
            for (auto& v : A) v = u(rng);
            for (auto& v : B) v = u(rng);
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++)
                    for (int k = 0; k < K; k++)
                        want[(size_t)i * K + k] += A[(size_t)i * N + j] * B[(size_t)j * K + k];
            float* dA = cuda_malloc_f(A.size());
            float* dB = cuda_malloc_f(B.size());
            float* dC = cuda_malloc_f(want.size());
            upload_f(dA, A); upload_f(dB, B);
            solve(dA, dB, dC, M, N, K);
            cuda_sync();
            std::vector<float> got(want.size());
            cuda_memcpy_d2h(got.data(), dC, want.size() * sizeof(float));
            bool ok = allclose_f(got, want, 1e-4f, 1e-4f, detail);
            cuda_free_all();
            return ok;
        };
        if (!run(1, 1, 1)) { fprintf(stderr, "matmul 1x1x1: %s\n", detail.c_str()); fails++; }
        if (!run(5, 1, 7)) { fprintf(stderr, "matmul N=1: %s\n", detail.c_str()); fails++; }
        if (!run(1, 9, 13)) { fprintf(stderr, "matmul M=1: %s\n", detail.c_str()); fails++; }
        if (!run(101, 3, 7)) { fprintf(stderr, "matmul prime: %s\n", detail.c_str()); fails++; }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
