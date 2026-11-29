// Spec: Attention With Sinks (medium)
// LeetGPU challenge 112: query i attends key j iff j<=i AND (j<ns OR
// j>=i-ws+1); softmax over allowed; output = attn·V. Q/K/V (M,d).
// tol 1e-5. Perf: M=5000, d=128, ns=4, ws=1024.
// Signature: solve(const float* Q, const float* K, const float* V,
//                  float* output, int M, int d, int num_sinks,
//                  int window_size)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int d,
                      int num_sinks, int window_size);

namespace {

struct Case {
    int M, d, ns, ws;
    unsigned seed;
    bool handmade;
    std::vector<float> hq, hk, hv;
};

void reference(const std::vector<float>& Q, const std::vector<float>& K,
               const std::vector<float>& V, std::vector<float>& out, int M, int d, int ns,
               int ws) {
    out.assign((size_t)M * d, 0.0f);
    float scale = std::sqrt((float)d);
    std::vector<float> scores;
    for (int i = 0; i < M; i++) {
        int nmax = i + 1;
        scores.assign(nmax, -INFINITY);
        bool any = false;
        float m = -INFINITY;
        for (int j = 0; j < nmax; j++) {
            bool allowed = (j < ns) || (j >= i - ws + 1);
            if (!allowed) continue;
            float acc = 0.0f;
            for (int k = 0; k < d; k++) acc += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
            scores[j] = acc / scale;
            m = std::max(m, scores[j]);
            any = true;
        }
        if (!any) continue;
        float z = 0.0f;
        for (int j = 0; j < nmax; j++) {
            if (scores[j] == -INFINITY) continue;
            scores[j] = std::exp(scores[j] - m);
            z += scores[j];
        }
        for (int k = 0; k < d; k++) {
            float acc = 0.0f;
            for (int j = 0; j < nmax; j++) {
                if (scores[j] == -INFINITY || scores[j] == 0.0f) {
                    if (scores[j] != 0.0f) continue;
                }
                acc += scores[j] * V[(size_t)j * d + k];
            }
            out[(size_t)i * d + k] = acc / z;
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int M = c.M, d = c.d, ns = c.ns, ws = c.ws;
    size_t n = (size_t)M * d;
    std::vector<float> Q = c.hq, K = c.hk, V = c.hv;
    if (!c.handmade) {
        std::mt19937 rng(c.seed);
        std::uniform_real_distribution<float> uq(-1.0f, 1.0f), uv(-1.0f, 1.0f);
        Q.resize(n);
        K.resize(n);
        V.resize(n);
        for (auto& v : Q) v = uq(rng);
        for (auto& v : K) v = uq(rng);
        for (auto& v : V) v = uv(rng);
    }
    float* dQ = cuda_malloc_f(n);
    float* dK = cuda_malloc_f(n);
    float* dV = cuda_malloc_f(n);
    float* dO = cuda_malloc_f(n);
    upload_f(dQ, Q);
    upload_f(dK, K);
    upload_f(dV, V);
    solve(dQ, dK, dV, dO, M, d, ns, ws);
    cuda_sync();
    std::vector<float> href, got(n);
    reference(Q, K, V, href, M, d, ns, ws);
    cuda_memcpy_d2h(got.data(), dO, n * sizeof(float));
    bool ok = compare_f(dO, href.data(), n, 1e-5f, 1e-5f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    std::vector<Case> cases = {
        {4, 4, 2, 2, 0, true,
         // example from upstream (Q=K=identity-like, V listed)
         {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
         {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
         {1, 0.5f, -0.5f, 2, -1, 2, 3, -2, 4, -2, 1, 0, 0, 1, -1, 3}},
        {1, 4, 1, 1, 1, false, {}, {}, {}},  // single token
        {3, 4, 2, 2, 2, false, {}, {}, {}},
        {6, 4, 2, 2, 3, false, {}, {}, {}},  // window=2
        {64, 32, 4, 16, 4, false, {}, {}, {}},
        {100, 48, 2, 32, 5, false, {}, {}, {}},
        {255, 64, 4, 1, 6, false, {}, {}, {}},  // window=1: only self + sinks
        {512, 64, 4, 128, 7, false, {}, {}, {}},
        {1024, 128, 8, 256, 8, false, {}, {}, {}},
        {5000, 128, 4, 1024, 9, false, {}, {}, {}}, // perf shape
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "sinks-attn M=%d d=%d ns=%d ws=%d: %s\n", c.M, c.d, c.ns, c.ws,
                    detail.c_str());
            return 1;
        }
    }
    return 0;
}
