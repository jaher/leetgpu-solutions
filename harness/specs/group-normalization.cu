// Spec: Group Normalization (medium)
// LeetGPU challenge 105: per (n, g) group of C/G consecutive channels,
// stats over (C/G, H, W); Y = gamma*(X-mean)/sqrt(var+eps)+beta (biased
// var, torch F.group_norm). tol 1e-4.
// Perf: N=8, C=512, H=W=64, G=32.
// Signature: solve(const float* X, const float* gamma, const float* beta,
//                  float* Y, int N, int C, int H, int W, int G, float eps)
#include "../spec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* X, const float* gamma, const float* beta, float* Y, int N,
                      int C, int H, int W, int G, float eps);

namespace {

struct Case {
    int N, C, H, W, G;
    unsigned seed;
    int kind;  // 0 = randn, 1 = zeros, 2 = handmade-constant (example)
    float glo, ghi, blo, bhi;
};

void reference(const std::vector<float>& X, const std::vector<float>& gamma,
               const std::vector<float>& beta, std::vector<float>& Y, int N, int C, int H, int W,
               int G, float eps) {
    Y.assign((size_t)N * C * H * W, 0.0f);
    int HW = H * W, cg = C / G;
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < G; g++) {
            double s = 0.0, ss = 0.0;
            int cnt = cg * HW;
            for (int c = 0; c < cg; c++)
                for (int i = 0; i < HW; i++) {
                    float v = X[(((size_t)n * C + g * cg + c) * HW) + i];
                    s += v;
                    ss += (double)v * v;
                }
            float mean = (float)(s / cnt);
            float var = (float)(ss / cnt) - mean * mean;
            float inv = 1.0f / std::sqrt(var + eps);
            for (int c = 0; c < cg; c++) {
                float gm = gamma[g * cg + c], bt = beta[g * cg + c];
                for (int i = 0; i < HW; i++) {
                    size_t idx = ((size_t)n * C + g * cg + c) * HW + i;
                    Y[idx] = (X[idx] - mean) * inv * gm + bt;
                }
            }
        }
    }
}

bool check_case(const Case& c, std::string& detail) {
    int N = c.N, C = c.C, H = c.H, W = c.W, G = c.G;
    size_t n = (size_t)N * C * H * W;
    std::mt19937 rng(c.seed);
    std::uniform_real_distribution<float> ux(c.kind == 2 ? 0.0f : -3.0f,
                                             c.kind == 2 ? 0.0f : 3.0f);
    (void)ux;
    std::uniform_real_distribution<float> ug(c.glo, c.ghi);
    std::uniform_real_distribution<float> ub(c.blo, c.bhi);
    std::vector<float> X(n), gamma(C), beta(C);
    if (c.kind == 1) {
        std::fill(X.begin(), X.end(), 0.0f);
        std::fill(gamma.begin(), gamma.end(), 1.0f);
        std::fill(beta.begin(), beta.end(), 0.0f);
    } else if (c.kind == 2) {
        // example: channels 0..3 constant [1,3,2,6], HW=4
        const float ch[4] = {1.0f, 3.0f, 2.0f, 6.0f};
        for (int cc = 0; cc < 4; cc++)
            for (int i = 0; i < H * W; i++) X[(size_t)cc * H * W + i] = ch[cc];
        std::fill(gamma.begin(), gamma.end(), 1.0f);
        std::fill(beta.begin(), beta.end(), 0.0f);
    } else {
        std::uniform_real_distribution<float> ux2(-3.0f, 3.0f);
        for (auto& v : X) v = ux2(rng);
        for (auto& v : gamma) v = ug(rng);
        for (auto& v : beta) v = ub(rng);
    }
    float* dX = cuda_malloc_f(n);
    float* dG = cuda_malloc_f(C);
    float* dB = cuda_malloc_f(C);
    float* dY = cuda_malloc_f(n);
    upload_f(dX, X);
    upload_f(dG, gamma);
    upload_f(dB, beta);
    solve(dX, dG, dB, dY, N, C, H, W, G, 1e-5f);
    cuda_sync();
    std::vector<float> href, got(n);
    reference(X, gamma, beta, href, N, C, H, W, G, 1e-5f);
    cuda_memcpy_d2h(got.data(), dY, n * sizeof(float));
    bool ok = compare_f(dY, href.data(), n, 1e-4f, 1e-4f, detail);
    cuda_free_all();
    return ok;
}

}  // namespace

extern "C" int run_spec() {
    const Case cases[] = {
        {1, 4, 2, 2, 2, 0, 2, 1.0f, 1.0f, 0.0f, 0.0f},  // example
        {2, 8, 4, 4, 1, 1, 0, 0.5f, 1.5f, -1.0f, 1.0f}, // layernorm-like
        {2, 4, 3, 3, 4, 2, 0, 1.0f, 1.0f, 0.0f, 0.0f},  // instancenorm-like
        {2, 8, 4, 4, 2, 3, 1, 1.0f, 1.0f, 0.0f, 0.0f},  // zeros
        {2, 6, 4, 4, 3, 4, 0, 0.5f, 2.0f, -2.0f, 2.0f}, // negatives + gamma/beta
        {3, 12, 7, 7, 4, 5, 0, 0.5f, 2.0f, -1.0f, 1.0f},// non-pow2
        {4, 32, 16, 16, 8, 6, 0, 0.5f, 1.5f, -0.5f, 0.5f},
        {2, 64, 32, 32, 16, 7, 0, 0.5f, 1.5f, -1.0f, 1.0f},
        {2, 16, 8, 32, 4, 8, 0, 0.8f, 1.2f, -0.5f, 0.5f}, // non-square
        {8, 512, 64, 64, 32, 9, 0, 0.5f, 1.5f, -0.5f, 0.5f}, // perf shape
    };
    for (const Case& c : cases) {
        std::string detail;
        if (!check_case(c, detail)) {
            fprintf(stderr, "groupnorm N=%d C=%d H=%d W=%d G=%d: %s\n", c.N, c.C, c.H, c.W, c.G,
                    detail.c_str());
            return 1;
        }
    }
    return 0;
}
