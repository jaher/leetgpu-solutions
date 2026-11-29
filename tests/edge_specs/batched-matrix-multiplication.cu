// Edge-case tests: batched-matrix-multiplication (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/batched-matrix-multiplication.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "batched-matrix-multiplication: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // batch=1 (degenerate); prime dims; K=1
    {
        std::mt19937 rng(141);
        std::uniform_real_distribution<float> u(-2.f, 2.f);
        auto run = [&](int B, int M, int N, int K) {
            size_t na = (size_t)B * M * K, nb = (size_t)B * K * N, nc = (size_t)B * M * N;
            std::vector<float> A(na), Bv(nb), want(nc, 0.f);
            for (auto& v : A) v = u(rng);
            for (auto& v : Bv) v = u(rng);
            for (int b = 0; b < B; b++)
                for (int i = 0; i < M; i++)
                    for (int k = 0; k < K; k++)
                        for (int j = 0; j < N; j++)
                            want[(((size_t)b * M + i) * N) + j] +=
                                A[(((size_t)b * M + i) * K) + k] * Bv[(((size_t)b * K + k) * N) + j];
            float* dA = cuda_malloc_f(na);
            float* dB = cuda_malloc_f(nb);
            float* dC = cuda_malloc_f(nc);
            upload_f(dA, A); upload_f(dB, Bv);
            solve(dA, dB, dC, B, M, N, K);
            cuda_sync();
            std::vector<float> got(nc);
            cuda_memcpy_d2h(got.data(), dC, nc * sizeof(float));
            bool ok = allclose_f(got, want, 1e-4f, 1e-4f, detail);
            cuda_free_all();
            return ok;
        };
        if (!run(1, 4, 4, 4)) { fprintf(stderr, "bmm batch=1: %s\n", detail.c_str()); fails++; }
        if (!run(3, 5, 7, 1)) { fprintf(stderr, "bmm K=1: %s\n", detail.c_str()); fails++; }
        if (!run(2, 13, 3, 11)) { fprintf(stderr, "bmm prime: %s\n", detail.c_str()); fails++; }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
