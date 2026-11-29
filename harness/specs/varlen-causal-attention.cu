// Spec: Varlen Causal Attention (medium)
// LeetGPU challenge 102: packed varlen sequences; query i (seq s, local
// pos p) attends keys cu[s]..cu[s]+p; softmax per row; output = attn·V.
// Q/K/V (T,d), cu_seqlens (S+1). tol 1e-4.
// Perf: T=8192, S=32, d=64.
// Signature: solve(const float* Q, const float* K, const float* V,
//                  const int* cu_seqlens, float* output, int T, int d,
//                  int S)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, const int* cu_seqlens,
                      float* output, int T, int d, int S);

namespace {

struct Case {
    std::vector<int> lengths;
    int d;
    unsigned seed;
    int kind;  // 0 = randn, 1 = zeros, 2 = negative
};

void reference(const std::vector<float>& Q, const std::vector<float>& K,
               const std::vector<float>& V, const std::vector<int>& cu, std::vector<float>& out,
               int T, int d, int S) {
    out.assign((size_t)T * d, 0.0f);
    float scale = std::sqrt((float)d);
    std::vector<float> scores;
    for (int s = 0; s < S; s++) {
        int start = cu[s], end = cu[s + 1];
        for (int i = start; i < end; i++) {
            int nkeys = i - start + 1;
            scores.assign(nkeys, 0.0f);
            float m = -INFINITY;
            for (int j = 0; j < nkeys; j++) {
                float acc = 0.0f;
                for (int dd = 0; dd < d; dd++)
                    acc += Q[(size_t)i * d + dd] * K[(size_t)(start + j) * d + dd];
                scores[j] = acc / scale;
                m = std::max(m, scores[j]);
            }
            float z = 0.0f;
            for (int j = 0; j < nkeys; j++) {
                scores[j] = std::exp(scores[j] - m);
                z += scores[j];
            }
            for (int dd = 0; dd < d; dd++) {
                float acc = 0.0f;
                for (int j = 0; j < nkeys; j++)
                    acc += scores[j] * V[(size_t)(start + j) * d + dd];
                out[(size_t)i * d + dd] = acc / z;
            }
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int S = (int)c.lengths.size();
    int T = 0;
    for (int l : c.lengths) T += l;
    int d = c.d;
    std::vector<int> cu(S + 1, 0);
    for (int s = 0; s < S; s++) cu[s + 1] = cu[s] + c.lengths[s];
    size_t n = (size_t)T * d;
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q(n), K(n), V(n);
    if (c.kind == 1) {
        std::fill(Q.begin(), Q.end(), 0.0f);
        std::fill(K.begin(), K.end(), 0.0f);
        std::fill(V.begin(), V.end(), 0.0f);
    } else if (c.kind == 2) {
        for (auto& v : Q) v = -nd(rng);
        for (auto& v : K) v = -nd(rng);
        for (auto& v : V) v = -nd(rng);
    } else {
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
    }

    float* dQ = cuda_malloc_f(n);
    float* dK = cuda_malloc_f(n);
    float* dV = cuda_malloc_f(n);
    float* dO = cuda_malloc_f(n);
    int* dCU = (int*)cuda_malloc_i(cu.size());
    upload_f(dQ, Q);
    upload_f(dK, K);
    upload_f(dV, V);
    upload_i(dCU, cu);

    solve(dQ, dK, dV, dCU, dO, T, d, S);
    cuda_sync();

    std::vector<float> href, got(n);
    reference(Q, K, V, cu, href, T, d, S);
    cuda_memcpy_d2h(got.data(), dO, n * sizeof(float));
    bool ok = compare_f(dO, href.data(), n, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        {{1}, 4, 1, 0},                          // single length-1 sequence
        {{8}, 16, 2, 0},                         // one standard causal sequence
        {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 8, 3, 0}, // many len-1
        {{3, 5, 2, 4}, 16, 4, 0},                // mixed short
        {{16, 32, 8, 64}, 32, 5, 0},
        {{7, 13, 5, 30, 11}, 64, 6, 0},          // non-pow2
        {{6, 10, 4}, 16, 7, 1},                  // zeros
        {{12, 20}, 32, 8, 2},                    // negative
        {{128, 64, 192, 96, 32, 160, 48, 224}, 64, 9, 0}, // realistic
        {{2, 2, 2, 2, 2, 2, 2, 2, 200}, 64, 10, 0}, // many short + one long
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            int T = 0;
            for (int l : c.lengths) T += l;
            fprintf(stderr, "varlen-attn T=%d d=%d S=%zu kind=%d: %s\n", T, c.d, c.lengths.size(),
                    c.kind, detail.c_str());
            return 1;
        }
    }
    return 0;
}
