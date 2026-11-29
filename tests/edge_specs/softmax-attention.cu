// Edge-case tests: softmax-attention (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/softmax-attention.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "softmax-attention: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // M=1, N=1 (single query, single key → output = V); d=1
    {
        std::vector<float> Q = {2.0f}, K = {1.5f}, V = {7.0f};
        std::vector<float> want = {7.0f};  // softmax over one key = 1
        float* dQ = cuda_malloc_f(1); float* dK = cuda_malloc_f(1);
        float* dV = cuda_malloc_f(1); float* dO = cuda_malloc_f(1);
        upload_f(dQ, Q); upload_f(dK, K); upload_f(dV, V);
        solve(dQ, dK, dV, dO, 1, 1, 1);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), dO, 4);
        if (std::fabs(got[0] - 7.0f) > 1e-5f) {
            fprintf(stderr, "smattn 1x1: got %g\n", got[0]);
            fails++;
        }
        cuda_free_all();
    }
    {
        // d=1 with several keys: softmax over scores s_j = q*k_j
        int M = 1, N = 5, d = 1;
        std::vector<float> Q = {1.0f};
        std::vector<float> K = {0.5f, -0.5f, 2.0f, 0.0f, 1.0f};
        std::vector<float> V = {1, 2, 3, 4, 5};
        std::vector<float> s(N);
        float m = -INFINITY;
        for (int j = 0; j < N; j++) { s[j] = Q[0] * K[j]; m = std::max(m, s[j]); }
        std::vector<float> w(N);
        float z = 0.0f;
        for (int j = 0; j < N; j++) { w[j] = std::exp(s[j] - m); z += w[j]; }
        std::vector<float> want(d, 0.0f);
        for (int j = 0; j < N; j++)
            for (int k = 0; k < d; k++) want[k] += w[j] / z * V[j];
        float* dQ = cuda_malloc_f(M * d); float* dK = cuda_malloc_f(N * d);
        float* dV = cuda_malloc_f(N * d); float* dO = cuda_malloc_f(M * d);
        upload_f(dQ, Q); upload_f(dK, K); upload_f(dV, V);
        solve(dQ, dK, dV, dO, M, N, d);
        cuda_sync();
        std::vector<float> got(d);
        cuda_memcpy_d2h(got.data(), dO, d * sizeof(float));
        if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "smattn d=1: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
