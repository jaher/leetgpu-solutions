// Spec: Kimi Delta Attention (medium)
// LeetGPU challenge 120: per batch, state S (d,d); per step:
// S *= diag(a_t); kS = k^T S; S += b_t k_t (v_t - kS)^T; o_t = S^T q_t.
// Q/K/V/alpha (B,T,d), beta (B,T). tol 1e-3.
// Perf: B=4, T=8192, d=128.
// Signature: solve(const float* Q, const float* K, const float* V,
//                  const float* alpha, const float* beta, float* output,
//                  int batch, int seq_len, int d)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, const float* alpha,
                      const float* beta, float* output, int batch, int seq_len, int d);

namespace {

struct Case {
    int B, T, d;
    unsigned seed;
    int kind;  // 0 = randn, 1 = zero_kv, 2 = alpha_one
};

void reference(const std::vector<float>& Q, const std::vector<float>& K,
               const std::vector<float>& V, const std::vector<float>& alpha,
               const std::vector<float>& beta, std::vector<float>& out, int B, int T, int d) {
    out.assign((size_t)B * T * d, 0.0f);
    for (int b = 0; b < B; b++) {
        std::vector<float> S((size_t)d * d, 0.0f);
        for (int t = 0; t < T; t++) {
            float bt = beta[(size_t)b * T + t];
            for (int i = 0; i < d; i++) {
                float a = alpha[((size_t)b * T + t) * d + i];
                for (int j = 0; j < d; j++) S[(size_t)i * d + j] *= a;
            }
            std::vector<float> kS(d, 0.0f);
            for (int j = 0; j < d; j++) {
                float acc = 0.0f;
                for (int i = 0; i < d; i++)
                    acc += K[((size_t)b * T + t) * d + i] * S[(size_t)i * d + j];
                kS[j] = acc;
            }
            for (int i = 0; i < d; i++) {
                float kv = K[((size_t)b * T + t) * d + i];
                for (int j = 0; j < d; j++) {
                    float vv = V[((size_t)b * T + t) * d + j];
                    S[(size_t)i * d + j] += bt * kv * (vv - kS[j]);
                }
            }
            for (int j = 0; j < d; j++) {
                float acc = 0.0f;
                for (int i = 0; i < d; i++)
                    acc += Q[((size_t)b * T + t) * d + i] * S[(size_t)i * d + j];
                out[((size_t)b * T + t) * d + j] = acc;
            }
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, T = c.T, d = c.d;
    size_t n = (size_t)B * T * d, nb = (size_t)B * T;
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<float> Q(n), K(n), V(n), A(n), Bt(nb);
    for (auto& v : Q) v = nd(rng);
    if (c.kind == 1) {
        std::fill(K.begin(), K.end(), 0.0f);
        std::fill(V.begin(), V.end(), 0.0f);
    } else {
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
    }
    if (c.kind == 2) {
        std::fill(A.begin(), A.end(), 1.0f);
    } else {
        for (auto& v : A) v = u01(rng) * 0.5f + 0.4f;  // decay in [0.4, 0.9]
    }
    for (auto& v : Bt) v = u01(rng);

    float *dQ = cuda_malloc_f(n), *dK = cuda_malloc_f(n), *dV = cuda_malloc_f(n);
    float *dA = cuda_malloc_f(n), *dB = cuda_malloc_f(nb), *dO = cuda_malloc_f(n);
    upload_f(dQ, Q);
    upload_f(dK, K);
    upload_f(dV, V);
    upload_f(dA, A);
    upload_f(dB, Bt);
    solve(dQ, dK, dV, dA, dB, dO, B, T, d);
    cuda_sync();
    std::vector<float> href, got(n);
    reference(Q, K, V, A, Bt, href, B, T, d);
    cuda_memcpy_d2h(got.data(), dO, n * sizeof(float));
    bool ok = compare_f(dO, href.data(), n, 1e-3f, 1e-3f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        {1, 1, 1, 0, 0},
        {1, 2, 2, 1, 0},
        {1, 4, 4, 2, 1},   // zero k/v
        {2, 8, 4, 3, 2},   // alpha = 1
        {2, 16, 8, 4, 0},
        {2, 64, 32, 5, 0},
        {1, 30, 7, 6, 0},  // non-pow2
        {3, 100, 24, 7, 0},
        {2, 200, 64, 8, 0},
        {2, 1024, 128, 9, 0},
        {4, 8192, 128, 10, 0}, // perf shape
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "kimi B=%d T=%d d=%d kind=%d: %s\n", c.B, c.T, c.d, c.kind,
                    detail.c_str());
            return 1;
        }
    }
    return 0;
}
