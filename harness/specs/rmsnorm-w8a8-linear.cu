// Spec: Fused RMSNorm + W8A8 linear (hard)
// LeetGPU challenge 149: RMSNorm -> per-token int8 quantize (RNE) -> int8 GEMM with
// exact int32 accumulate -> dequant. Tolerance: quantization-boundary flips change
// one q level: output shifts by s_i*w_scale_j*W ≈ small; use 3e-3 absolute + 1e-4
// relative (the statement explicitly allows boundary moves).
// Perf: M=N=K=4096.
// Signature: solve(x, gamma, W, w_scale, output, M, N, K)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <cstdint>

extern "C" void solve(const float* x, const float* gamma, const int8_t* W, const float* w_scale,
                      float* output, int M, int N, int K);

static bool run_case(const std::vector<float>& x, const std::vector<float>& gamma,
                     const std::vector<int8_t>& W, const std::vector<float>& w_scale,
                     int M, int N, int K, const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)M * K);
    int* d_g = (int*)cuda_malloc_f(K);
    int* d_W = cuda_malloc_i((size_t)N * K);
    int* d_ws = (int*)cuda_malloc_f(N);
    int* d_out = (int*)cuda_malloc_f((size_t)M * N);
    std::vector<float> g((size_t)M * N, 777.0f);
    cuda_memcpy_h2d(d_out, g.data(), (size_t)M * N * 4);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)M * K * 4);
    cuda_memcpy_h2d(d_g, gamma.data(), K * 4);
    cuda_memcpy_h2d(d_W, W.data(), (size_t)N * K);
    cuda_memcpy_h2d(d_ws, w_scale.data(), N * 4);
    solve((float*)d_x, (float*)d_g, (const int8_t*)d_W, (float*)d_ws, (float*)d_out, M, N, K);
    cuda_sync();
    std::vector<float> got((size_t)M * N);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)M * N * 4);
    // reference (double math, float rint boundaries may differ by 1 level — allowed)
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<float> q(K);
    for (int i = 0; i < M; i++) {
        double ms = 0;
        for (int k = 0; k < K; k++) ms += (double)x[(size_t)i * K + k] * x[(size_t)i * K + k];
        double rstd = 1.0 / sqrt(ms / K + 1e-6);
        float mx = 0.0f;
        for (int k = 0; k < K; k++) {
            q[k] = (float)((double)x[(size_t)i * K + k] * rstd * gamma[k]);
            if (fabsf(q[k]) > mx) mx = fabsf(q[k]);
        }
        float s = mx / 127.0f;
        for (int j = 0; j < N; j++) {
            double acc = 0;
            for (int k = 0; k < K; k++) {
                float lvl = (s == 0.0f) ? 0.0f : rintf((double)(q[k] / s));
                if (lvl > 127) lvl = 127;
                if (lvl < -127) lvl = -127;
                acc += (double)(int)lvl * W[(size_t)j * K + k];
            }
            float r = (float)(s * (double)w_scale[j] * acc);
            float df = fabsf(got[(size_t)i * N + j] - r);
            // boundary flips: one level of W magnitude contribution
            if (df > 3e-3f + 1e-4f * fabsf(r)) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
        }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d N=%d K=%d: %s", tag, M, N, K, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(97);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> wb(-127, 127);

    // statement example (hand-checked)
    {
        std::vector<float> x = {3, -1, 0, 1, 1, 1, 1, 1};
        std::vector<float> gamma = {1, 1, 1, 1};
        std::vector<int8_t> W = {1, 0, 0, 0, 0, 2, -2, 0, 10, 10, 10, 10};
        std::vector<float> ws = {0.5f, 0.25f, 0.01f};
        std::vector<float> want = {0.9045f, -0.2991f, 0.1809f, 0.5f, 0.0f, 0.4f};
        int* d_x = (int*)cuda_malloc_f(8); int* d_g = (int*)cuda_malloc_f(4);
        int* d_W = cuda_malloc_i(12); int* d_ws = (int*)cuda_malloc_f(3);
        int* d_out = (int*)cuda_malloc_f(6);
        cuda_memcpy_h2d(d_x, x.data(), 32); cuda_memcpy_h2d(d_g, gamma.data(), 16);
        cuda_memcpy_h2d(d_W, W.data(), 12); cuda_memcpy_h2d(d_ws, ws.data(), 12);
        solve((float*)d_x, (float*)d_g, (const int8_t*)d_W, (float*)d_ws, (float*)d_out, 2, 3, 4);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), d_out, 24);
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (fabsf(got[i] - want[i]) > 5e-3f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // all-zero row (s=0 -> q=0)
    {
        int M = 3, N = 4, K = 8;
        std::vector<float> x((size_t)M * K, 0.0f), gamma(K, 1.0f), ws(N, 0.01f);
        std::vector<int8_t> W((size_t)N * K);
        for (auto& v : W) v = (int8_t)wb(rng);
        x[0] = 1.0f; x[K] = 2.0f;   // rows 1,2 nonzero; row 0 zero... wait row 0 nonzero now
        x[0] = 0.0f;                // row 0 all zero
        if (!run_case(x, gamma, W, ws, M, N, K, "zero-row")) return 1;
    }
    // outliers (60x) per the constraint note
    {
        int M = 4, N = 8, K = 64;
        std::vector<float> x((size_t)M * K), gamma(K), ws(N);
        for (auto& v : x) v = nd(rng);
        x[K + 5] *= 60.0f;           // one outlier element in row 1
        for (int k = 0; k < K; k++) x[(size_t)2 * K + k] *= 3.0f;   // row 2 scaled
        for (auto& v : gamma) v = 0.5f + 0.5f * (float)((int)(rng() % 100)) / 100.0f;
        for (auto& v : ws) v = 1.0f / (127.0f * sqrtf((float)K));
        std::vector<int8_t> W((size_t)N * K);
        for (auto& v : W) v = (int8_t)wb(rng);
        if (!run_case(x, gamma, W, ws, M, N, K, "outliers")) return 1;
    }
    // odd dims
    {
        int M = 5, N = 7, K = 61;
        std::vector<float> x((size_t)M * K), gamma(K), ws(N);
        for (auto& v : x) v = nd(rng);
        for (auto& v : gamma) v = 1.0f;
        for (auto& v : ws) v = 1.0f / (127.0f * sqrtf((float)K));
        std::vector<int8_t> W((size_t)N * K);
        for (auto& v : W) v = (int8_t)wb(rng);
        if (!run_case(x, gamma, W, ws, M, N, K, "odd-dims")) return 1;
    }
    // moderate
    {
        int M = 64, N = 128, K = 256;
        std::vector<float> x((size_t)M * K), gamma(K), ws(N);
        for (auto& v : x) v = nd(rng);
        for (auto& v : gamma) v = 0.5f + (float)((int)(rng() % 100)) / 100.0f;
        for (auto& v : ws) v = 1.0f / (127.0f * sqrtf((float)K));
        std::vector<int8_t> W((size_t)N * K);
        for (auto& v : W) v = (int8_t)wb(rng);
        if (!run_case(x, gamma, W, ws, M, N, K, "moderate")) return 1;
    }
    // perf shape
    {
        int M = 4096, N = 4096, K = 4096;
        std::vector<float> x((size_t)M * K), gamma(K), ws(N);
        for (auto& v : x) v = nd(rng);
        for (auto& v : gamma) v = 0.5f + (float)((int)(rng() % 100)) / 100.0f;
        for (auto& v : ws) v = 1.0f / (127.0f * sqrtf((float)K));
        std::vector<int8_t> W((size_t)N * K);
        for (auto& v : W) v = (int8_t)wb(rng);
        if (!run_case(x, gamma, W, ws, M, N, K, "perf-shape")) return 1;
    }
    printf("rmsnorm-w8a8-linear: all ok\n");
    return 0;
}
