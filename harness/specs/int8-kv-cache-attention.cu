// Spec: INT8 KV-Cache Attention (medium)
// LeetGPU challenge 96: single query per head; dequantized
// scores[h,s] = Q[h]·(K8[h,s]*ks[h,s])/sqrt(D); softmax over s;
// out[h,d] = Σ_s w[h,s]*V8[h,s,d]*vs[h,s]. tol 1e-3.
// Perf: H=32, S=8192, D=128.
// Signature: solve(const float* Q, const signed char* K_int8,
//                  const signed char* V_int8, const float* k_scale,
//                  const float* v_scale, float* output, int num_heads,
//                  int seq_len, int head_dim)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* Q, const signed char* K_int8, const signed char* V_int8,
                      const float* k_scale, const float* v_scale, float* output, int num_heads,
                      int seq_len, int head_dim);

namespace {

struct Case {
    int H, S, D;
    unsigned seed;
    bool zero_q;
};

void reference(const std::vector<float>& Q, const std::vector<signed char>& K8,
               const std::vector<signed char>& V8, const std::vector<float>& ks,
               const std::vector<float>& vs, std::vector<float>& out, int H, int S, int D) {
    out.assign((size_t)H * D, 0.0f);
    float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> scores(S);
    for (int h = 0; h < H; h++) {
        float m = -INFINITY;
        for (int s = 0; s < S; s++) {
            float acc = 0.0f;
            for (int d = 0; d < D; d++)
                acc += Q[(size_t)h * D + d] * ((float)K8[((size_t)h * S + s) * D + d] * ks[(size_t)h * S + s]);
            scores[s] = acc * scale;
            m = std::max(m, scores[s]);
        }
        float z = 0.0f;
        for (int s = 0; s < S; s++) {
            scores[s] = std::exp(scores[s] - m);
            z += scores[s];
        }
        for (int d = 0; d < D; d++) {
            float acc = 0.0f;
            for (int s = 0; s < S; s++)
                acc += scores[s] * ((float)V8[((size_t)h * S + s) * D + d] * vs[(size_t)h * S + s]);
            out[(size_t)h * D + d] = acc / z;
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int H = c.H, S = c.S, D = c.D;
    size_t nq = (size_t)H * D, nkv = (size_t)H * S * D, ns = (size_t)H * S;
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_int_distribution<int> i8(-128, 127);
    std::vector<float> Q(nq), ks(ns), vs(ns);
    std::vector<signed char> K8(nkv), V8(nkv);
    if (c.zero_q)
        std::fill(Q.begin(), Q.end(), 0.0f);
    else
        for (auto& v : Q) v = nd(rng);
    for (auto& v : K8) v = (signed char)i8(rng);
    for (auto& v : V8) v = (signed char)i8(rng);
    for (auto& v : ks) v = u01(rng) * 0.1f + 0.01f;
    for (auto& v : vs) v = u01(rng) * 0.1f + 0.01f;

    float* dQ = cuda_malloc_f(nq);
    float* dKS = cuda_malloc_f(ns);
    float* dVS = cuda_malloc_f(ns);
    float* dO = cuda_malloc_f(nq);
    signed char* dK8;
    signed char* dV8;
    cudaMalloc(&dK8, nkv);
    cudaMalloc(&dV8, nkv);
    upload_f(dQ, Q);
    upload_f(dKS, ks);
    upload_f(dVS, vs);
    cuda_memcpy_h2d(dK8, K8.data(), nkv);
    cuda_memcpy_h2d(dV8, V8.data(), nkv);

    solve(dQ, dK8, dV8, dKS, dVS, dO, H, S, D);
    cuda_sync();

    std::vector<float> href, got(nq);
    reference(Q, K8, V8, ks, vs, href, H, S, D);
    cuda_memcpy_d2h(got.data(), dO, nq * sizeof(float));
    bool ok = compare_f(dO, href.data(), nq, 1e-3f, 1e-3f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        // upstream functional tests
        {1, 1, 8, 0, false},
        {1, 2, 8, 1, false},
        {2, 4, 8, 2, false},
        {1, 8, 16, 3, true},   // zero Q: uniform weights
        {4, 16, 64, 4, false},
        {8, 64, 64, 5, false},
        {2, 30, 64, 6, false}, // non-pow2
        {4, 100, 64, 7, false},
        {16, 512, 64, 8, false},
        {32, 256, 128, 9, false},
        // handmade example
        {1, 3, 4, 10, false},
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "int8-kv-attn H=%d S=%d D=%d zeroq=%d: %s\n", c.H, c.S, c.D,
                    (int)c.zero_q, detail.c_str());
            return 1;
        }
    }
    return 0;
}
