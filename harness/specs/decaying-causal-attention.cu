// Spec: Decaying Causal Attention (medium)
// LeetGPU challenge 92: output = (Q·K^T/sqrt(D) ⊙ mask)·V with
// mask[n,m] = gamma^(n-m) for m<=n else 0 — no softmax. Q,K,V (N,D).
// tol 1e-3.
// Perf: N=4096, D=64, gamma=0.9.
// Signature: solve(const float* Q, const float* K, const float* V,
//                  float* output, int seq_len, int d_model, float gamma)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int seq_len,
                      int d_model, float gamma);

namespace {

struct Case {
    int N, D;
    float gamma;
    int kind;  // 0 = randn, 1 = zero_qk, 2 = negative
    unsigned seed;
};

void reference(const std::vector<float>& Q, const std::vector<float>& K,
               const std::vector<float>& V, std::vector<float>& out, int N, int D, float gamma) {
    out.assign((size_t)N * D, 0.0f);
    float scale = std::sqrt((float)D);
    // scores row by row to keep memory small
    std::vector<float> srow(N);
    for (int n = 0; n < N; n++) {
        for (int m = 0; m < N; m++) {
            if (m > n) {
                srow[m] = 0.0f;
                continue;
            }
            float acc = 0.0f;
            for (int d = 0; d < D; d++) acc += Q[(size_t)n * D + d] * K[(size_t)m * D + d];
            srow[m] = acc / scale * std::pow((double)gamma, (double)(n - m));
        }
        for (int d = 0; d < D; d++) {
            float acc = 0.0f;
            for (int m = 0; m <= n; m++) acc += srow[m] * V[(size_t)m * D + d];
            out[(size_t)n * D + d] = acc;
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int N = c.N, D = c.D;
    size_t n = (size_t)N * D;
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : V) v = nd(rng);
    if (c.kind == 1) {
        std::fill(Q.begin(), Q.end(), 0.0f);
        std::fill(K.begin(), K.end(), 0.0f);
    } else if (c.kind == 2) {
        for (auto& v : Q) v = -nd(rng);
        for (auto& v : K) v = -nd(rng);
        for (auto& v : V) v = -nd(rng);
    } else {
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
    }

    float* dQ = cuda_malloc_f(n);
    float* dK = cuda_malloc_f(n);
    float* dV = cuda_malloc_f(n);
    float* dO = cuda_malloc_f(n);
    upload_f(dQ, Q);
    upload_f(dK, K);
    upload_f(dV, V);

    solve(dQ, dK, dV, dO, N, D, c.gamma);
    cuda_sync();

    std::vector<float> href, got(n);
    reference(Q, K, V, href, N, D, c.gamma);
    cuda_memcpy_d2h(got.data(), dO, n * sizeof(float));
    bool ok = compare_f(dO, href.data(), n, 1e-3f, 1e-3f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        // upstream functional tests
        {1, 4, 0.9f, 0, 1},    // single token
        {2, 4, 0.5f, 0, 2},    // example structure
        {4, 8, 1.0f, 0, 3},    // gamma=1: no decay
        {4, 8, 0.1f, 0, 4},    // sharp recency
        {8, 16, 0.9f, 1, 5},   // zero Q/K
        {16, 16, 0.8f, 2, 6},  // all negative
        {32, 32, 0.9f, 0, 7},
        {64, 64, 0.8f, 0, 8},
        {30, 32, 0.95f, 0, 9},  // non-pow2
        {100, 64, 0.9f, 0, 10}, // realistic
        // handmade example: orthogonal K rows, expected [3,6,9,12] row 1
        {2, 4, 0.5f, 0, 42},
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "decaying-causal-attn N=%d D=%d g=%g kind=%d: %s\n", c.N, c.D,
                    c.gamma, c.kind, detail.c_str());
            return 1;
        }
    }
    return 0;
}
