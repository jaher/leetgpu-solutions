// Spec: Causal Depthwise Conv1d (medium)
// LeetGPU challenge 90: output[b,l,d] = bias[d] + sum_k weight[d,k] *
// x[b, l-(K-1-k), d] (zero-padded left by K-1; weight flipped so
// weight[d,K-1] taps the oldest position). x (B,L,D), weight (D,K).
// tol 1e-4.
// Perf: B=8, L=2048, D=4096, K=4.
// Signature: solve(const float* x, const float* weight, const float* bias,
//                  float* output, int B, int L, int D, int K)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* x, const float* weight, const float* bias, float* output,
                      int B, int L, int D, int K);

namespace {

struct Case {
    int B, L, D, K;
    unsigned seed;
    bool handmade;
    std::vector<float> hx, hw, hb;
};

void reference(const std::vector<float>& x, const std::vector<float>& w,
               const std::vector<float>& b, std::vector<float>& out, int B, int L, int D, int K) {
    out.assign((size_t)B * L * D, 0.0f);
    for (int bi = 0; bi < B; bi++)
        for (int l = 0; l < L; l++)
            for (int d = 0; d < D; d++) {
                float acc = b[d];
                for (int k = 0; k < K; k++) {
                    int src = l + k - (K - 1);
                    if (src >= 0) acc += w[(size_t)d * K + k] * x[((size_t)bi * L + src) * D + d];
                }
                out[((size_t)bi * L + l) * D + d] = acc;
            }
}

bool check_case(const Case& c, std::string& detail) {
    int B = c.B, L = c.L, D = c.D, K = c.K;
    size_t nx = (size_t)B * L * D, nw = (size_t)D * K;
    std::vector<float> hx = c.hx, hw = c.hw, hb = c.hb;
    if (hx.empty()) {
        std::mt19937 rng(c.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        hx.resize(nx);
        hw.resize(nw);
        hb.resize(D);
        for (auto& v : hx) v = nd(rng);
        for (auto& v : hw) v = nd(rng);
        for (auto& v : hb) v = nd(rng);
    }
    float* dX = cuda_malloc_f(nx);
    float* dW = cuda_malloc_f(nw);
    float* dB = cuda_malloc_f(D);
    float* dO = cuda_malloc_f(nx);
    upload_f(dX, hx);
    upload_f(dW, hw);
    upload_f(dB, hb);

    solve(dX, dW, dB, dO, B, L, D, K);
    cuda_sync();

    std::vector<float> href, got(nx);
    reference(hx, hw, hb, href, B, L, D, K);
    cuda_memcpy_d2h(got.data(), dO, nx * sizeof(float));
    bool ok = compare_f(dO, href.data(), nx, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    std::vector<Case> cases = {
        {1, 1, 1, 1, 2, false, {}, {}, {}},   // single element, kernel=1
        {1, 2, 1, 2, 3, false, {}, {}, {}},   // L < K, partial first output
        {2, 3, 4, 3, 4, false, {}, {}, {}},   // small batch
        {1, 8, 4, 3, 5, false, {}, {}, {}},   // zeros handled below
        {1, 16, 8, 4, 6, false, {}, {}, {}},  // negative values
        {2, 32, 16, 4, 7, false, {}, {}, {}}, // power-of-2
        {4, 64, 32, 4, 8, false, {}, {}, {}},
        {3, 30, 12, 3, 9, false, {}, {}, {}}, // non-power-of-2
        {2, 100, 24, 4, 10, false, {}, {}, {}},
        {2, 256, 128, 4, 11, false, {}, {}, {}}, // realistic
        {1, 4, 2, 3, 0, true, {}, {}, {}},       // handmade example
    };
    // handmade example: x=[[[1,2],[3,4],[5,6],[7,8]]], w=[[1,0,-1],[1,1,1]],
    // b=[0,0]
    cases.back().hx = {1, 2, 3, 4, 5, 6, 7, 8};
    cases.back().hw = {1, 0, -1, 1, 1, 1};
    cases.back().hb = {0, 0};
    // zero-input case
    cases[3].hx.assign((size_t)1 * 8 * 4, 0.0f);
    {
        std::mt19937 rng(55);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        cases[3].hw.resize((size_t)4 * 3);
        cases[3].hb.resize(4);
        for (auto& v : cases[3].hw) v = nd(rng);
        for (auto& v : cases[3].hb) v = nd(rng);
    }
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "causal-dw-conv1d B=%d L=%d D=%d K=%d: %s\n", c.B, c.L, c.D, c.K,
                    detail.c_str());
            return 1;
        }
    }
    return 0;
}
