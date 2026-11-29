// Edge-case tests: grouped-query-attention (medium/easy coverage complement).
// Reuses the harness spec's reference via include; run_spec() first
// re-runs the harness cases (regression guard), then applies
// family-specific edge cases below.
#define run_spec harness_run_spec
#include "../common.cuh"
#include "../../harness/specs/grouped-query-attention.cu"
#undef run_spec

extern "C" int run_spec() {
    // 1. regression guard: the harness's own cases must still pass
    if (harness_run_spec() != 0) {
        fprintf(stderr, "grouped-query-attention: harness regression FAILED\n");
        return 1;
    }
    // 2. edge cases
    int fails = 0;
    std::string detail;
    // num_kv_heads = 1 (broadcast to all q heads); seq_len=1
    {
        std::mt19937 rng(191);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        int qh = 4, kvh = 1, S = 3, D = 8;
        size_t nq = (size_t)qh * S * D, nkv = (size_t)kvh * S * D;
        std::vector<float> Q(nq), K(nkv), V(nkv), want(nq, 0.f);
        for (auto& v : Q) v = u(rng);
        for (auto& v : K) v = u(rng);
        for (auto& v : V) v = u(rng);
        float scale = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < qh; h++) {
            int g = h / (qh / kvh);
            for (int i = 0; i < S; i++) {
                // NON-causal: softmax over ALL S keys (per harness ref)
                std::vector<float> sc(S);
                float m = -INFINITY;
                for (int j = 0; j < S; j++) {
                    float acc = 0.0f;
                    for (int d = 0; d < D; d++)
                        acc += Q[((size_t)h * S + i) * D + d] * K[((size_t)g * S + j) * D + d];
                    sc[j] = acc * scale;
                    m = std::max(m, sc[j]);
                }
                float z = 0.0f;
                for (int j = 0; j < S; j++) { sc[j] = std::exp(sc[j] - m); z += sc[j]; }
                for (int d = 0; d < D; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j < S; j++)
                        acc += sc[j] / z * V[((size_t)g * S + j) * D + d];
                    want[((size_t)h * S + i) * D + d] = acc;
                }
            }
        }
        float* dQ = cuda_malloc_f(nq); float* dK = cuda_malloc_f(nkv);
        float* dV = cuda_malloc_f(nkv); float* dO = cuda_malloc_f(nq);
        upload_f(dQ, Q); upload_f(dK, K); upload_f(dV, V);
        solve(dQ, dK, dV, dO, qh, kvh, S, D);
        cuda_sync();
        std::vector<float> got(nq);
        cuda_memcpy_d2h(got.data(), dO, nq * sizeof(float));
        if (!allclose_f(got, want, 1e-4f, 1e-4f, detail)) {
            fprintf(stderr, "gqa kvh=1: %s\n", detail.c_str());
            fails++;
        }
        cuda_free_all();
    }

    if (fails == 0) printf("    edge cases: PASS\n");
    return fails;
}
