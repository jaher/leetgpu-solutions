// Edge-case tests: matrix-power (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/matrix-power.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "matrix-power: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // P=0 (identity); P=1 (copy); prime size
    {
        std::mt19937 rng(151);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        int N = 5;
        std::vector<float> A((size_t)N * N);
        for (auto& v : A) v = u(rng);
        // P=0 → identity
        {
            std::vector<float> want((size_t)N * N, 0.f);
            for (int i = 0; i < N; i++) want[(size_t)i * N + i] = 1.0f;
            float* dI = cuda_malloc_f(A.size());
            float* dO = cuda_malloc_f(A.size());
            upload_f(dI, A);
            solve(dI, dO, N, 0);
            cuda_sync();
            std::vector<float> got(A.size());
            cuda_memcpy_d2h(got.data(), dO, A.size() * sizeof(float));
            if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
                fprintf(stderr, "matpow P=0: %s\n", detail.c_str());
                fails++;
            }
            cuda_free_all();
        }
        // P=1 → A itself
        {
            float* dI = cuda_malloc_f(A.size());
            float* dO = cuda_malloc_f(A.size());
            upload_f(dI, A);
            solve(dI, dO, N, 1);
            cuda_sync();
            std::vector<float> got(A.size());
            cuda_memcpy_d2h(got.data(), dO, A.size() * sizeof(float));
            if (!allclose_f(got, A, 1e-5f, 1e-5f, detail)) {
                fprintf(stderr, "matpow P=1: %s\n", detail.c_str());
                fails++;
            }
            cuda_free_all();
        }
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
