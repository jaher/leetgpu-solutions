// Edge-case tests: rope-embedding (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/rope-embedding.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "rope-embedding: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // rotate_half form: out = Q*cos + rotate_half(Q)*sin, cos/sin (M,D)
    // half-duplicated. D=2 single pair; M=1.
    {
        int M = 1, D = 2;
        std::vector<float> Q = {3.0f, 4.0f};
        // rotate_half([a, b]) = [-b, a]
        std::vector<float> cos = {0.6f, 0.6f}, sin = {0.8f, 0.8f};
        std::vector<float> rh = {-4.0f, 3.0f};
        std::vector<float> want(2);
        for (int d = 0; d < D; d++) want[d] = Q[d] * cos[d] + rh[d] * sin[d];
        float* dQ = cuda_malloc_f(2);
        float* dC = cuda_malloc_f(2);
        float* dS = cuda_malloc_f(2);
        float* dO = cuda_malloc_f(2);
        upload_f(dQ, Q); upload_f(dC, cos); upload_f(dS, sin);
        solve(dQ, dC, dS, dO, M, D);
        cuda_sync();
        std::vector<float> got(2);
        cuda_memcpy_d2h(got.data(), dO, 8);
        if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "rope D=2: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
