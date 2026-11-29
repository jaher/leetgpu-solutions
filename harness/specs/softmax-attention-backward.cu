// Spec: Softmax Attention Backward (medium)
// LeetGPU challenge 111: S = Q·K^T/sqrt(d); P = softmax(S) over keys;
// dV = P^T·dO; dP = dO·V^T; dS = (dP⊙P − P·rowsum(dP⊙P))/sqrt(d);
// dQ = dS·K; dK = dS^T·Q. tol 1e-4.
// Perf: M=8192, N=4096, d=128.
// Signature: solve(const float* Q, const float* K, const float* V,
//                  const float* dO, float* dQ, float* dK, float* dV,
//                  int M, int N, int d)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ,
                      float* dK, float* dV, int M, int N, int d);

namespace {

struct Case {
    int M, N, d;
    unsigned seed;
    bool handmade;
    std::vector<float> hq, hk, hv, hdo;
};

void reference(const std::vector<float>& Q, const std::vector<float>& K,
               const std::vector<float>& V, const std::vector<float>& dO, std::vector<float>& dq,
               std::vector<float>& dk, std::vector<float>& dv, int M, int N, int d) {
    float scale = std::sqrt((float)d);
    // S and P
    std::vector<float> P((size_t)M * N);
    for (int i = 0; i < M; i++) {
        std::vector<float> s(N);
        float m = -INFINITY;
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < d; k++) acc += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
            s[j] = acc / scale;
            m = std::max(m, s[j]);
        }
        float z = 0.0f;
        for (int j = 0; j < N; j++) {
            s[j] = std::exp(s[j] - m);
            z += s[j];
        }
        for (int j = 0; j < N; j++) P[(size_t)i * N + j] = s[j] / z;
    }
    dq.assign((size_t)M * d, 0.0f);
    dk.assign((size_t)N * d, 0.0f);
    dv.assign((size_t)N * d, 0.0f);
    // dV = P^T · dO
    for (int j = 0; j < N; j++)
        for (int k = 0; k < d; k++) {
            float acc = 0.0f;
            for (int i = 0; i < M; i++) acc += P[(size_t)i * N + j] * dO[(size_t)i * d + k];
            dv[(size_t)j * d + k] = acc;
        }
    // dS = (dP⊙P − P·rowsum(dP⊙P))/scale, dP = dO·V^T
    std::vector<float> dS((size_t)M * N);
    for (int i = 0; i < M; i++) {
        float rs = 0.0f;
        for (int j = 0; j < N; j++) {
            float dp = 0.0f;
            for (int k = 0; k < d; k++) dp += dO[(size_t)i * d + k] * V[(size_t)j * d + k];
            rs += dp * P[(size_t)i * N + j];
        }
        for (int j = 0; j < N; j++) {
            float dp = 0.0f;
            for (int k = 0; k < d; k++) dp += dO[(size_t)i * d + k] * V[(size_t)j * d + k];
            dS[(size_t)i * N + j] = (dp * P[(size_t)i * N + j] - P[(size_t)i * N + j] * rs) / scale;
        }
    }
    // dQ = dS · K
    for (int i = 0; i < M; i++)
        for (int k = 0; k < d; k++) {
            float acc = 0.0f;
            for (int j = 0; j < N; j++) acc += dS[(size_t)i * N + j] * K[(size_t)j * d + k];
            dq[(size_t)i * d + k] = acc;
        }
    // dK = dS^T · Q
    for (int j = 0; j < N; j++)
        for (int k = 0; k < d; k++) {
            float acc = 0.0f;
            for (int i = 0; i < M; i++) acc += dS[(size_t)i * N + j] * Q[(size_t)i * d + k];
            dk[(size_t)j * d + k] = acc;
        }
}

bool check_case(const Case& c, std::string& detail) {
    int M = c.M, N = c.N, d = c.d;
    size_t nMN = (size_t)M * N, nMd = (size_t)M * d, nNd = (size_t)N * d;
    std::vector<float> Q = c.hq, K = c.hk, V = c.hv, dO = c.hdo;
    if (!c.handmade) {
        std::mt19937 rng(c.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        Q.resize(nMd);
        K.resize(nNd);
        V.resize(nNd);
        dO.resize(nMd);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        for (auto& v : dO) v = nd(rng);
    }
    float *dQ_, *dK_, *dV_, *dDO, *dDQ, *dDK, *dDV;
    dQ_ = cuda_malloc_f(nMd);
    dK_ = cuda_malloc_f(nNd);
    dV_ = cuda_malloc_f(nNd);
    dDO = cuda_malloc_f(nMd);
    dDQ = cuda_malloc_f(nMd);
    dDK = cuda_malloc_f(nNd);
    dDV = cuda_malloc_f(nNd);
    upload_f(dQ_, Q);
    upload_f(dK_, K);
    upload_f(dV_, V);
    upload_f(dDO, dO);
    solve(dQ_, dK_, dV_, dDO, dDQ, dDK, dDV, M, N, d);
    cuda_sync();
    std::vector<float> dq, dk, dv;
    reference(Q, K, V, dO, dq, dk, dv, M, N, d);
    bool ok = compare_f(dDQ, dq.data(), nMd, 1e-4f, 1e-4f, detail);
    if (ok) ok = compare_f(dDK, dk.data(), nNd, 1e-4f, 1e-4f, detail);
    if (ok) ok = compare_f(dDV, dv.data(), nNd, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    std::vector<Case> cases = {
        {1, 1, 1, 0, true, {1}, {1}, {2}, {1}},
        {2, 3, 4, 0, true,
         {1, 0, 0, 0, 0, 1, 0, 0},
         {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0},
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
         {1, 0, 0, 0, 0, 1, 0, 0}},
        {3, 2, 4, 1, false, {}, {}, {}, {}},
        {4, 4, 3, 2, false, {}, {}, {}, {}},
        {16, 16, 8, 3, false, {}, {}, {}, {}},
        {64, 128, 32, 4, false, {}, {}, {}, {}},
        {30, 15, 7, 5, false, {}, {}, {}, {}},
        {100, 255, 50, 6, false, {}, {}, {}, {}},
        {512, 512, 64, 7, false, {}, {}, {}, {}},
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "attn-bwd M=%d N=%d d=%d: %s\n", c.M, c.N, c.d, detail.c_str());
            return 1;
        }
    }
    return 0;
}
