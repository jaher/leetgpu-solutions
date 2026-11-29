// Spec: Fused linear cross-entropy (hard)
// LeetGPU challenge 129: mean CE loss without materializing N x V logits.
// loss[0] = mean_i(logsumexp_i - z[i, target[i]]), z = X W^T.
// Tolerance 1e-3 (fp32 GEMM + online LSE; large-logit cases exercise stability).
// Perf: N=4096, D=1024, V=32768.
// Signature: solve(X, W, targets, loss, N, D, V)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* X, const float* W, const int* targets, float* loss, int N, int D,
                      int V);

static bool run_case(const std::vector<float>& X, const std::vector<float>& W,
                     const std::vector<int>& targets, int N, int D, int V,
                     const char* tag) {
    int* d_X = (int*)cuda_malloc_f((size_t)N * D);
    int* d_W = (int*)cuda_malloc_f((size_t)V * D);
    int* d_t = cuda_malloc_i(N);
    int* d_loss = (int*)cuda_malloc_f(1);
    std::vector<float> g(1, 777.0f);
    cuda_memcpy_h2d(d_loss, g.data(), 4);
    cuda_memcpy_h2d(d_X, X.data(), (size_t)N * D * 4);
    cuda_memcpy_h2d(d_W, W.data(), (size_t)V * D * 4);
    cuda_memcpy_h2d(d_t, targets.data(), N * 4);
    solve((float*)d_X, (float*)d_W, (int*)d_t, (float*)d_loss, N, D, V);
    cuda_sync();
    std::vector<float> got(1);
    cuda_memcpy_d2h(got.data(), d_loss, 4);
    // double reference
    double total = 0;
    for (int i = 0; i < N; i++) {
        double mx = -1e300;
        std::vector<double> z(V);
        for (int v = 0; v < V; v++) {
            double s = 0;
            for (int d = 0; d < D; d++)
                s += (double)X[(size_t)i * D + d] * W[(size_t)v * D + d];
            z[v] = s;
            if (s > mx) mx = s;
        }
        double L = 0;
        for (int v = 0; v < V; v++) L += exp(z[v] - mx);
        total += log(L) + mx - z[targets[i]];
    }
    float want = (float)(total / N);
    float df = fabsf(got[0] - want);
    bool ok = df <= 1e-3f + 1e-3f * fabsf(want);
    printf("%-12s N=%d D=%d V=%d: %s (got %g want %g)", tag, N, D, V,
           ok ? "ok" : "FAIL", got[0], want);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(79);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example: hand-computed 0.8103
    {
        std::vector<float> X = {1, 0, 0, 2};
        std::vector<float> W = {1, 0, 0, 1, 1, 1};
        std::vector<int> t = {0, 2};
        int* d_X = (int*)cuda_malloc_f(4); int* d_W = (int*)cuda_malloc_f(6);
        int* d_t = cuda_malloc_i(2); int* d_loss = (int*)cuda_malloc_f(1);
        std::vector<float> g(1, 777.0f);
        cuda_memcpy_h2d(d_loss, g.data(), 4);
        cuda_memcpy_h2d(d_X, X.data(), 16); cuda_memcpy_h2d(d_W, W.data(), 24);
        cuda_memcpy_h2d(d_t, t.data(), 8);
        solve((float*)d_X, (float*)d_W, (int*)d_t, (float*)d_loss, 2, 2, 3);
        cuda_sync();
        std::vector<float> got(1);
        cuda_memcpy_d2h(got.data(), d_loss, 4);
        bool ok = fabsf(got[0] - 0.8103f) < 1e-3f;
        printf("%-12s %s (got %g want 0.8103)\n", "example", ok ? "ok" : "FAIL", got[0]);
        cuda_free_all();
        if (!ok) return 1;
    }
    // large logits (stability): scale X/W so logits reach ~hundreds
    {
        int N = 4, D = 8, V = 16;
        std::vector<float> X((size_t)N * D), W((size_t)V * D);
        for (auto& v : X) v = 30.0f * nd(rng);
        for (auto& v : W) v = nd(rng);
        std::vector<int> t(N);
        for (auto& v : t) v = rng() % V;
        if (!run_case(X, W, t, N, D, V, "large-logits")) return 1;
    }
    // small random
    {
        int N = 8, D = 16, V = 32;
        std::vector<float> X((size_t)N * D), W((size_t)V * D);
        for (auto& v : X) v = nd(rng);
        for (auto& v : W) v = nd(rng);
        std::vector<int> t(N);
        for (auto& v : t) v = rng() % V;
        if (!run_case(X, W, t, N, D, V, "small")) return 1;
    }
    // V not multiple of 64 (tile edge), D odd
    {
        int N = 5, D = 7, V = 66;
        std::vector<float> X((size_t)N * D), W((size_t)V * D);
        for (auto& v : X) v = nd(rng);
        for (auto& v : W) v = nd(rng);
        std::vector<int> t(N);
        for (auto& v : t) v = rng() % V;
        if (!run_case(X, W, t, N, D, V, "odd-tiles")) return 1;
    }
    // N not multiple of 64
    {
        int N = 70, D = 32, V = 128;
        std::vector<float> X((size_t)N * D), W((size_t)V * D);
        for (auto& v : X) v = nd(rng);
        for (auto& v : W) v = nd(rng);
        std::vector<int> t(N);
        for (auto& v : t) v = rng() % V;
        if (!run_case(X, W, t, N, D, V, "n70")) return 1;
    }
    // moderate realistic
    {
        int N = 256, D = 128, V = 2048;
        std::vector<float> X((size_t)N * D), W((size_t)V * D);
        for (auto& v : X) v = nd(rng);
        for (auto& v : W) v = nd(rng);
        std::vector<int> t(N);
        for (auto& v : t) v = rng() % V;
        if (!run_case(X, W, t, N, D, V, "moderate")) return 1;
    }
    // perf shape
    {
        int N = 4096, D = 1024, V = 32768;
        std::vector<float> X((size_t)N * D), W((size_t)V * D);
        for (auto& v : X) v = nd(rng);
        for (auto& v : W) v = nd(rng);
        std::vector<int> t(N);
        for (auto& v : t) v = rng() % V;
        if (!run_case(X, W, t, N, D, V, "perf-shape")) return 1;
    }
    printf("fused-linear-cross-entropy: all ok\n");
    return 0;
}
