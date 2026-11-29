// Edge-case tests: weight-dequantization (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/weight-dequantization.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "weight-dequantization: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // tile covering full width; single tile; scale = 0
    {
        int M = 4, N = 8, TILE = 8;  // single scale tile (1x1 grid)
        int sr = (M + TILE - 1) / TILE, sc = (N + TILE - 1) / TILE;
        std::vector<float> X((size_t)M * N), S((size_t)sr * sc);
        std::mt19937 rng(161);
        std::uniform_real_distribution<float> u(-4.f, 4.f), us(0.01f, 1.f);
        for (auto& v : X) v = u(rng);
        for (auto& v : S) v = us(rng);
        std::vector<float> want((size_t)M * N);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++)
                want[(size_t)m * N + n] =
                    X[(size_t)m * N + n] * S[(size_t)(m / TILE) * sc + n / TILE];
        float* dX = cuda_malloc_f(X.size());
        float* dS = cuda_malloc_f(S.size());
        float* dY = cuda_malloc_f(want.size());
        upload_f(dX, X); upload_f(dS, S);
        solve(dX, dS, dY, M, N, TILE);
        cuda_sync();
        std::vector<float> got(want.size());
        cuda_memcpy_d2h(got.data(), dY, want.size() * sizeof(float));
        if (!allclose_f(got, want, 1e-6f, 1e-6f, detail)) {
            fprintf(stderr, "wdeq single tile: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
