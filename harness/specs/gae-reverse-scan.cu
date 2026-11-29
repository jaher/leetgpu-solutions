// Spec: GAE Reverse Scan (medium)
// LeetGPU challenge 110: deltas[t] = r[t] + gamma*v[t+1] - v[t]
// (v[S]=0); advantages[t] = deltas[t] + decay*advantages[t+1] with
// decay = gamma*lam, reverse recurrence with zero initial carry. tol 1e-3.
// Perf: B=64, S=4096.
// Signature: solve(const float* rewards, const float* values,
//                  float* advantages, float gamma, float lam, int B, int S)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* rewards, const float* values, float* advantages, float gamma,
                      float lam, int B, int S);

namespace {

struct Case {
    int B, S;
    float gamma, lam;
    unsigned seed;
    bool handmade;
    std::vector<float> hr, hv;
};

void reference(const std::vector<float>& r, const std::vector<float>& v, std::vector<float>& out,
               int B, int S, float gamma, float lam) {
    out.assign((size_t)B * S, 0.0f);
    float decay = gamma * lam;
    for (int b = 0; b < B; b++) {
        float carry = 0.0f;
        for (int t = S - 1; t >= 0; t--) {
            float nv = (t + 1 < S) ? v[(size_t)b * S + t + 1] : 0.0f;
            float delta = r[(size_t)b * S + t] + gamma * nv - v[(size_t)b * S + t];
            carry = delta + decay * carry;
            out[(size_t)b * S + t] = carry;
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, S = c.S;
    size_t n = (size_t)B * S;
    std::vector<float> r = c.hr, v = c.hv;
    if (!c.handmade) {
        std::mt19937 rng(c.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        r.resize(n);
        v.resize(n);
        for (auto& x : r) x = nd(rng);
        for (auto& x : v) x = nd(rng);
    }
    float* dR = cuda_malloc_f(n);
    float* dV = cuda_malloc_f(n);
    float* dA = cuda_malloc_f(n);
    upload_f(dR, r);
    upload_f(dV, v);
    solve(dR, dV, dA, c.gamma, c.lam, B, S);
    cuda_sync();
    std::vector<float> href, got(n);
    reference(r, v, href, B, S, c.gamma, c.lam);
    cuda_memcpy_d2h(got.data(), dA, n * sizeof(float));
    bool ok = compare_f(dA, href.data(), n, 1e-3f, 1e-3f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    std::vector<Case> cases = {
        {1, 1, 0.99f, 0.95f, 0, true, {2.0f}, {0.5f}},
        {1, 2, 0.99f, 0.95f, 0, true, {1.0f, -1.0f}, {0.0f, 0.5f}},
        {1, 4, 0.9f, 0.5f, 0, true, {1, 2, 3, 4}, {0.5f, 1, 1.5f, 2}}, // example
        {2, 4, 0.99f, 0.95f, 0, true, {0, 0, 0, 0, 0, 0, 0, 0},
         {0, 0, 0, 0, 0, 0, 0, 0}},
        {1, 4, 0.0f, 0.95f, 0, true, {1, -2, 3, -4}, {0.5f, 1, -1, 2}}, // gamma=0
        {1, 4, 0.9f, 0.0f, 0, true, {1, 2, 3, 4}, {0.5f, 1, 1.5f, 2}},  // lam=0
        {1, 4, 0.99f, 0.95f, 0, true, {-1, -2, 3, -4}, {1, -1, 2, -2}},
        {4, 16, 0.99f, 0.95f, 1, false, {}, {}},
        {8, 64, 1.0f, 1.0f, 2, false, {}, {}}, // decay=1
        {2, 30, 0.99f, 0.95f, 3, false, {}, {}},
        {4, 100, 0.9f, 0.8f, 4, false, {}, {}},
        {2, 257, 0.99f, 0.95f, 5, false, {}, {}}, // partial final chunk
        {16, 1024, 0.99f, 0.95f, 6, false, {}, {}},
        {64, 4096, 0.99f, 0.95f, 7, false, {}, {}}, // perf shape
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "gae B=%d S=%d g=%g lam=%g: %s\n", c.B, c.S, c.gamma, c.lam,
                    detail.c_str());
            return 1;
        }
    }
    return 0;
}
