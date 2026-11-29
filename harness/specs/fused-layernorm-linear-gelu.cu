// Spec: Fused LayerNorm + Linear + erf-GELU (medium)
// LeetGPU challenge 131: y = gelu_erf(LN(x) W + b). Biased variance (divide K),
// large common offsets in x, exact erf GELU. Tolerance 2e-3 relative (fp32 GEMM
// at K=4096 accumulates ~1e-3).
// Perf: M=K=N=4096.
// Signature: solve(x, gamma, beta, W, bias, y, M, K, N, eps)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* gamma, const float* beta, const float* W,
                      const float* bias, float* y, int M, int K, int N, float eps);

static bool run_case(const std::vector<float>& x, const std::vector<float>& gamma,
                     const std::vector<float>& beta, const std::vector<float>& W,
                     const std::vector<float>& bias, int M, int K, int N, float eps,
                     const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)M * K);
    int* d_g = (int*)cuda_malloc_f(K);
    int* d_b = (int*)cuda_malloc_f(K);
    int* d_W = (int*)cuda_malloc_f((size_t)K * N);
    int* d_bias = (int*)cuda_malloc_f(N);
    int* d_y = (int*)cuda_malloc_f((size_t)M * N);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)M * K * 4);
    cuda_memcpy_h2d(d_g, gamma.data(), K * 4);
    cuda_memcpy_h2d(d_b, beta.data(), K * 4);
    cuda_memcpy_h2d(d_W, W.data(), (size_t)K * N * 4);
    cuda_memcpy_h2d(d_bias, bias.data(), N * 4);
    solve((float*)d_x, (float*)d_g, (float*)d_b, (float*)d_W, (float*)d_bias, (float*)d_y,
          M, K, N, eps);
    cuda_sync();
    // reference (double, row then gemm then gelu)
    std::vector<float> ref((size_t)M * N);
    std::vector<double> xh((size_t)M * K);
    for (int i = 0; i < M; i++) {
        double mu = 0;
        for (int j = 0; j < K; j++) mu += x[(size_t)i * K + j];
        mu /= K;
        double var = 0;
        for (int j = 0; j < K; j++) { double d = x[(size_t)i * K + j] - mu; var += d * d; }
        var /= K;
        double rstd = 1.0 / sqrt(var + eps);
        for (int j = 0; j < K; j++)
            xh[(size_t)i * K + j] = (x[(size_t)i * K + j] - mu) * rstd * gamma[j] + beta[j];
    }
    for (int i = 0; i < M; i++) {
        for (int n = 0; n < N; n++) {
            double h = bias[n];
            for (int j = 0; j < K; j++) h += xh[(size_t)i * K + j] * W[(size_t)j * N + n];
            ref[(size_t)i * N + n] = (float)(0.5 * h * (1.0 + erf(h / sqrt(2.0))));
        }
    }
    std::vector<float> got((size_t)M * N);
    cuda_memcpy_d2h(got.data(), d_y, (size_t)M * N * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d K=%d N=%d: %s", tag, M, K, N, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-0.5f, 0.5f);

    // statement example
    {
        std::vector<float> x = {1, 3, 2, 2};
        std::vector<float> gamma = {1, 1}, beta = {0, 0};
        std::vector<float> W = {1, -1, 0, 2};   // (K=2, N=2) row-major
        std::vector<float> bias = {0, 1};
        int* d_x = (int*)cuda_malloc_f(4); int* d_g = (int*)cuda_malloc_f(2);
        int* d_b = (int*)cuda_malloc_f(2); int* d_W = (int*)cuda_malloc_f(4);
        int* d_bias = (int*)cuda_malloc_f(2); int* d_y = (int*)cuda_malloc_f(4);
        cuda_memcpy_h2d(d_x, x.data(), 16); cuda_memcpy_h2d(d_g, gamma.data(), 8);
        cuda_memcpy_h2d(d_b, beta.data(), 8); cuda_memcpy_h2d(d_W, W.data(), 16);
        cuda_memcpy_h2d(d_bias, bias.data(), 8);
        solve((float*)d_x, (float*)d_g, (float*)d_b, (float*)d_W, (float*)d_bias, (float*)d_y,
              2, 2, 2, 1e-5f);
        cuda_sync();
        std::vector<float> want = {-0.1587f, 3.9999f, 0.0f, 0.8413f}, got(4);
        cuda_memcpy_d2h(got.data(), d_y, 16);
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 1e-3f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // large common offset (-1000) + nonzero gamma/beta
    {
        int M = 4, K = 64, N = 32;
        std::vector<float> x((size_t)M * K), gamma(K), beta(K), W((size_t)K * N), bias(N);
        for (auto& v : x) v = -1000.0f + xd(rng);
        for (auto& v : gamma) v = 0.5f + xd(rng);
        for (auto& v : beta) v = xd(rng);
        for (auto& v : W) v = wd(rng);
        for (auto& v : bias) v = xd(rng);
        if (!run_case(x, gamma, beta, W, bias, M, K, N, 1e-5f, "offset-1000")) return 1;
    }
    // K = 8192 (dynamic smem limit case), N small
    {
        int M = 3, K = 8192, N = 4;
        std::vector<float> x((size_t)M * K), gamma(K), beta(K), W((size_t)K * N), bias(N);
        for (auto& v : x) v = 500.0f + xd(rng);
        for (auto& v : gamma) v = 1.0f + 0.1f * xd(rng);
        for (auto& v : beta) v = xd(rng);
        for (auto& v : W) v = wd(rng);
        for (auto& v : bias) v = xd(rng);
        if (!run_case(x, gamma, beta, W, bias, M, K, N, 1e-5f, "k8192")) return 1;
    }
    // odd M/K/N edges
    {
        int M = 5, K = 17, N = 3;
        std::vector<float> x((size_t)M * K), gamma(K), beta(K), W((size_t)K * N), bias(N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : gamma) v = 0.5f + xd(rng);
        for (auto& v : beta) v = xd(rng);
        for (auto& v : W) v = wd(rng);
        for (auto& v : bias) v = xd(rng);
        if (!run_case(x, gamma, beta, W, bias, M, K, N, 1e-3f, "odd-edges")) return 1;
    }
    // perf shape
    {
        int M = 4096, K = 4096, N = 4096;
        std::vector<float> x((size_t)M * K), gamma(K), beta(K), W((size_t)K * N), bias(N);
        for (auto& v : x) v = -1000.0f + xd(rng);
        for (auto& v : gamma) v = 1.0f + 0.1f * xd(rng);
        for (auto& v : beta) v = xd(rng);
        for (auto& v : W) v = wd(rng);
        for (auto& v : bias) v = xd(rng);
        if (!run_case(x, gamma, beta, W, bias, M, K, N, 1e-5f, "perf-4096")) return 1;
    }
    printf("fused-layernorm-linear-gelu: all ok\n");
    return 0;
}
