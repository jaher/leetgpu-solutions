// Spec: SSM Selective Scan (medium)
// LeetGPU challenge 94: per (b,d) linear recurrence over N channels:
// h_t[n] = exp(delta*A[d,n])*h_{t-1}[n] + delta*B[b,t,n]*u[b,t,d];
// y[b,t,d] = sum_n C[b,t,n]*h_t[n] + skip[d]*u[b,t,d]. tol 1e-3.
// Perf: B=4, T=4096, D=512, N=16.
// Signature: solve(const float* u, const float* delta, const float* A,
//                  const float* B, const float* C, const float* skip,
//                  float* y, int batch, int seq_len, int d_model,
//                  int d_state)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* u, const float* delta, const float* A, const float* B,
                      const float* C, const float* skip, float* y, int batch, int seq_len,
                      int d_model, int d_state);

namespace {

struct Case {
    int B, T, D, N;
    unsigned seed;
    int kind;  // 0 = randn, 1 = zero_u, 2 = zero_delta
};

void reference(const std::vector<float>& u, const std::vector<float>& delta,
               const std::vector<float>& A, const std::vector<float>& B,
               const std::vector<float>& C, const std::vector<float>& skip,
               std::vector<float>& y, int Bt, int T, int D, int N) {
    y.assign((size_t)Bt * T * D, 0.0f);
    std::vector<float> h((size_t)D * N, 0.0f);
    for (int b = 0; b < Bt; b++) {
        std::fill(h.begin(), h.end(), 0.0f);
        for (int t = 0; t < T; t++) {
            for (int d = 0; d < D; d++) {
                for (int n = 0; n < N; n++) {
                    float ab = std::exp(delta[((size_t)b * T + t) * D + d] * A[(size_t)d * N + n]);
                    float bb = delta[((size_t)b * T + t) * D + d] * B[((size_t)b * T + t) * N + n];
                    h[(size_t)d * N + n] = ab * h[(size_t)d * N + n] + bb * u[((size_t)b * T + t) * D + d];
                    y[((size_t)b * T + t) * D + d] +=
                        C[((size_t)b * T + t) * N + n] * h[(size_t)d * N + n];
                }
                y[((size_t)b * T + t) * D + d] += skip[d] * u[((size_t)b * T + t) * D + d];
            }
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int Bt = c.B, T = c.T, D = c.D, N = c.N;
    size_t nu = (size_t)Bt * T * D, nbc = (size_t)Bt * T * N, na = (size_t)D * N;
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<float> u(nu), delta(nu), A(na), B(nbc), C(nbc), skip(D);
    if (c.kind == 1)
        std::fill(u.begin(), u.end(), 0.0f);
    else
        for (auto& v : u) v = nd(rng);
    if (c.kind == 2)
        std::fill(delta.begin(), delta.end(), 0.0f);
    else
        for (auto& v : delta) v = u01(rng) + 0.01f;
    for (auto& v : A) v = -u01(rng) - 0.01f;
    for (auto& v : B) v = nd(rng);
    for (auto& v : C) v = nd(rng);
    for (auto& v : skip) v = u01(rng);

    float* dU = cuda_malloc_f(nu);
    float* dD = cuda_malloc_f(nu);
    float* dA = cuda_malloc_f(na);
    float* dB = cuda_malloc_f(nbc);
    float* dC = cuda_malloc_f(nbc);
    float* dS = cuda_malloc_f(D);
    float* dY = cuda_malloc_f(nu);
    upload_f(dU, u);
    upload_f(dD, delta);
    upload_f(dA, A);
    upload_f(dB, B);
    upload_f(dC, C);
    upload_f(dS, skip);

    solve(dU, dD, dA, dB, dC, dS, dY, Bt, T, D, N);
    cuda_sync();

    std::vector<float> href, got(nu);
    reference(u, delta, A, B, C, skip, href, Bt, T, D, N);
    cuda_memcpy_d2h(got.data(), dY, nu * sizeof(float));
    bool ok = compare_f(dY, href.data(), nu, 1e-3f, 1e-3f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        // upstream functional tests
        {1, 1, 1, 4, 1, 0},     // single token
        {1, 2, 2, 2, 2, 0},     // tiny
        {1, 4, 4, 4, 3, 1},     // zero u
        {2, 4, 4, 4, 4, 2},     // zero delta
        {2, 16, 8, 4, 5, 0},
        {2, 64, 16, 8, 6, 0},
        {2, 30, 12, 4, 7, 0},   // non-pow2
        {3, 100, 24, 8, 8, 0},
        {2, 128, 32, 16, 9, 0}, // d_state=16
        {4, 256, 64, 16, 10, 0},// realistic
        {1, 4, 2, 2, 11, 0},    // example-shape sanity
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "ssm-scan B=%d T=%d D=%d N=%d kind=%d: %s\n", c.B, c.T, c.D, c.N,
                    c.kind, detail.c_str());
            return 1;
        }
    }
    return 0;
}
