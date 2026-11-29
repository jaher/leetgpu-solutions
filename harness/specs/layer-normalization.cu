// Spec: Layer Normalization (medium)
// LeetGPU challenge 113: per row of (N,C), biased-variance layernorm with
// weight/beta affine. tol 1e-4. Perf: N=65536, C=512.
// Signature: solve(const float* input, const float* weight,
//                  const float* bias, float* output, int N, int C,
//                  float eps)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* input, const float* weight, const float* bias, float* output,
                      int N, int C, float eps);

namespace {

struct Case {
    int N, C;
    unsigned seed;
    bool handmade;
    std::vector<float> hi, hw, hb;
    float xlo, xhi;
};

void reference(const std::vector<float>& in, const std::vector<float>& w,
               const std::vector<float>& b, std::vector<float>& out, int N, int C, float eps) {
    out.assign((size_t)N * C, 0.0f);
    for (int n = 0; n < N; n++) {
        double s = 0, ss = 0;
        for (int c = 0; c < C; c++) {
            float v = in[(size_t)n * C + c];
            s += v;
            ss += (double)v * v;
        }
        float mean = (float)(s / C);
        float var = (float)(ss / C) - mean * mean;
        float inv = 1.0f / std::sqrt(var + eps);
        for (int c = 0; c < C; c++) {
            size_t idx = (size_t)n * C + c;
            out[idx] = (in[idx] - mean) * inv * w[c] + b[c];
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int N = c.N, C = c.C;
    size_t n = (size_t)N * C;
    std::vector<float> in = c.hi, w = c.hw, b = c.hb;
    if (!c.handmade) {
        std::mt19937 rng(c.seed);
        std::uniform_real_distribution<float> ux(c.xlo, c.xhi), uw(0.5f, 2.0f),
            ub(-1.0f, 1.0f);
        in.resize(n);
        w.resize(C);
        b.resize(C);
        for (auto& v : in) v = ux(rng);
        for (auto& v : w) v = uw(rng);
        for (auto& v : b) v = ub(rng);
    }
    float* dI = cuda_malloc_f(n);
    float* dW = cuda_malloc_f(C);
    float* dB = cuda_malloc_f(C);
    float* dO = cuda_malloc_f(n);
    upload_f(dI, in);
    upload_f(dW, w);
    upload_f(dB, b);
    solve(dI, dW, dB, dO, N, C, 1e-5f);
    cuda_sync();
    std::vector<float> href, got(n);
    reference(in, w, b, href, N, C, 1e-5f);
    cuda_memcpy_d2h(got.data(), dO, n * sizeof(float));
    bool ok = compare_f(dO, href.data(), n, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    std::vector<Case> cases = {
        {2, 4, 0, true, {1, 2, 3, 4, -1, 0, 0, 1}, {1, 1, 1, 1}, {0, 0, 0, 0}, -5, 5},
        {1, 1, 0, true, {3.0f}, {2.0f}, {1.0f}, -5, 5},
        {2, 2, 0, true, {1, 2, 3, 4}, {1, 1}, {0, 0}, -5, 5},
        {4, 4, 0, true, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
         {1, 1, 1, 1}, {0, 0, 0, 0}, -5, 5},
        {8, 16, 1, false, {}, {}, {}, -5, 5},
        {4, 4096, 2, false, {}, {}, {}, -10, 10},
        {128, 256, 3, false, {}, {}, {}, -10, 10},
        {65536, 512, 4, false, {}, {}, {}, -5, 10}, // perf shape
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "layernorm N=%d C=%d: %s\n", c.N, c.C, detail.c_str());
            return 1;
        }
    }
    return 0;
}
