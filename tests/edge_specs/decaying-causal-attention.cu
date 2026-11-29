// Edge-case tests: decaying-causal-attention (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/decaying-causal-attention.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "decaying-causal-attention: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // NO softmax: output = Σ_m (q·k/scale · gamma^(n-m)) · V for m<=n.
    // seq_len=1 (single self term); gamma=1 (no decay); gamma=0 (only m=n).
    {
        std::vector<float> Q = {1.0f, 2.0f}, K = {0.5f, -1.0f}, V = {3.0f, -2.0f};
        float scale = std::sqrt(2.0f);
        float s = (Q[0] * K[0] + Q[1] * K[1]) / scale;  // gamma^0
        std::vector<float> want = {s * V[0], s * V[1]};
        float* dQ = cuda_malloc_f(2); float* dK = cuda_malloc_f(2);
        float* dV = cuda_malloc_f(2); float* dO = cuda_malloc_f(2);
        upload_f(dQ, Q); upload_f(dK, K); upload_f(dV, V);
        solve(dQ, dK, dV, dO, 1, 2, 0.9f);
        cuda_sync();
        std::vector<float> got(2);
        cuda_memcpy_d2h(got.data(), dO, 8);
        if (!allclose_f(got, want, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "decay-attn S=1: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }
    {
        int S = 4, d = 2;
        std::mt19937 rng(201);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        std::vector<float> Q((size_t)S * d), K((size_t)S * d), V((size_t)S * d), want((size_t)S * d, 0.f);
        for (auto& v : Q) v = u(rng);
        for (auto& v : K) v = u(rng);
        for (auto& v : V) v = u(rng);
        float scale = std::sqrt((float)d);
        for (int n = 0; n < S; n++)
            for (int k = 0; k < d; k++) {
                float acc = 0.0f;
                for (int m = 0; m <= n; m++) {
                    float qk = 0.0f;
                    for (int j = 0; j < d; j++) qk += Q[(size_t)n * d + j] * K[(size_t)m * d + j];
                    acc += qk / scale * std::pow(1.0, (double)(n - m)) * V[(size_t)m * d + k];
                }
                want[(size_t)n * d + k] = acc;
            }
        float* dQ = cuda_malloc_f(Q.size()); float* dK = cuda_malloc_f(K.size());
        float* dV = cuda_malloc_f(V.size()); float* dO = cuda_malloc_f(want.size());
        upload_f(dQ, Q); upload_f(dK, K); upload_f(dV, V);
        solve(dQ, dK, dV, dO, S, d, 1.0f);
        cuda_sync();
        std::vector<float> got(want.size());
        cuda_memcpy_d2h(got.data(), dO, want.size() * sizeof(float));
        if (!allclose_f(got, want, 1e-4f, 1e-4f, detail)) {
            fprintf(stderr, "decay-attn gamma=1: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
