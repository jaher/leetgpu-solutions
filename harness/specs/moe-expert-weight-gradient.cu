// Spec: MoE expert weight gradient (medium)
// LeetGPU challenge 155: dW[g] = X[s:e]^T x dY[s:e], ragged reduction, empty groups
// -> zeros. dW NOT zero-initialized (prefill 777). Tolerance 2e-3 (fp32 accumulation
// over up to 65k rows).
// Perf: G=64, M_total=32768, K=1024, N=512.
// Signature: solve(X, dY, group_offsets, dW, G, M_total, K, N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* X, const float* dY, const int* group_offsets, float* dW, int G,
                      int M_total, int K, int N);

static bool run_case(const std::vector<float>& X, const std::vector<float>& dY,
                     const std::vector<int>& go, int G, int M_total, int K, int N,
                     const char* tag) {
    int* d_X = (int*)cuda_malloc_f((size_t)M_total * K);
    int* d_dY = (int*)cuda_malloc_f((size_t)M_total * N);
    int* d_go = cuda_malloc_i(go.size());
    int* d_dW = (int*)cuda_malloc_f((size_t)G * K * N);
    std::vector<float> g((size_t)G * K * N, 777.0f);
    cuda_memcpy_h2d(d_dW, g.data(), (size_t)G * K * N * 4);
    cuda_memcpy_h2d(d_X, X.data(), (size_t)M_total * K * 4);
    cuda_memcpy_h2d(d_dY, dY.data(), (size_t)M_total * N * 4);
    cuda_memcpy_h2d(d_go, go.data(), (int)go.size() * 4);
    solve((float*)d_X, (float*)d_dY, (int*)d_go, (float*)d_dW, G, M_total, K, N);
    cuda_sync();
    // reference
    std::vector<float> ref((size_t)G * K * N);
    for (int gidx = 0; gidx < G; gidx++) {
        int s = go[gidx], e = go[gidx + 1];
        for (int k = 0; k < K; k++)
            for (int n = 0; n < N; n++) {
                double acc = 0;
                for (int m = s; m < e; m++) acc += (double)X[(size_t)m * K + k] * dY[(size_t)m * N + n];
                ref[((size_t)gidx * K + k) * N + n] = (float)acc;
            }
    }
    std::vector<float> got((size_t)G * K * N);
    cuda_memcpy_d2h(got.data(), d_dW, (size_t)G * K * N * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s G=%d M=%d K=%d N=%d: %s", tag, G, M_total, K, N, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(57);
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);

    // statement example
    {
        std::vector<float> X = {1, 2, 3, -1, 0, 4};
        std::vector<float> dY = {1, 0, 2, 1, -1, 3};
        std::vector<int> go = {0, 2, 2, 3};
        std::vector<float> w0 = {7, 3, 0, -1}, w1 = {0, 0, 0, 0}, w2 = {0, 0, -4, 12};
        int* d_X = (int*)cuda_malloc_f(6); int* d_dY = (int*)cuda_malloc_f(6);
        int* d_go = cuda_malloc_i(4); int* d_dW = (int*)cuda_malloc_f(12);
        std::vector<float> g12(12, 777.0f);
        cuda_memcpy_h2d(d_dW, g12.data(), 48);
        cuda_memcpy_h2d(d_X, X.data(), 24); cuda_memcpy_h2d(d_dY, dY.data(), 24);
        cuda_memcpy_h2d(d_go, go.data(), 16);
        solve((float*)d_X, (float*)d_dY, (int*)d_go, (float*)d_dW, 3, 3, 2, 2);
        cuda_sync();
        std::vector<float> got(12);
        cuda_memcpy_d2h(got.data(), d_dW, 48);
        bool ok = true;
        for (int i = 0; i < 4; i++) if (fabsf(got[i] - w0[i]) > 1e-4f) { printf("example: dw0[%d] got %g want %g\n", i, got[i], w0[i]); ok = false; }
        for (int i = 0; i < 4; i++) if (fabsf(got[4 + i] - w1[i]) > 1e-4f) { printf("example: dw1[%d] got %g want %g\n", i, got[4 + i], w1[i]); ok = false; }
        for (int i = 0; i < 4; i++) if (fabsf(got[8 + i] - w2[i]) > 1e-4f) { printf("example: dw2[%d] got %g want %g\n", i, got[8 + i], w2[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // all groups empty except one
    {
        int G = 4, M = 2, K = 3, N = 5;
        std::vector<float> X((size_t)M * K), dY((size_t)M * N);
        for (auto& v : X) v = xd(rng);
        for (auto& v : dY) v = xd(rng);
        std::vector<int> go = {0, 0, 0, 2, 2};   // groups 0,1,3 empty; group 2 has both rows
        if (!run_case(X, dY, go, G, M, K, N, "mostly-empty")) return 1;
    }
    // single row per group, many groups
    {
        int G = 8, M = 8, K = 4, N = 4;
        std::vector<float> X((size_t)M * K), dY((size_t)M * N);
        for (auto& v : X) v = xd(rng);
        for (auto& v : dY) v = xd(rng);
        std::vector<int> go(G + 1);
        for (int g = 0; g <= G; g++) go[g] = g;
        if (!run_case(X, dY, go, G, M, K, N, "one-row-each")) return 1;
    }
    // ragged sizes incl. rows > 64 (multi-tile reduction)
    {
        int G = 5, K = 8, N = 6;
        std::vector<int> go = {0, 1, 70, 70, 71, 130};
        int M = 130;
        std::vector<float> X((size_t)M * K), dY((size_t)M * N);
        for (auto& v : X) v = xd(rng);
        for (auto& v : dY) v = xd(rng);
        if (!run_case(X, dY, go, G, M, K, N, "ragged-130")) return 1;
    }
    // K,N not multiples of 64
    {
        int G = 3, K = 17, N = 13;
        std::vector<int> go = {0, 5, 5, 12};
        int M = 12;
        std::vector<float> X((size_t)M * K), dY((size_t)M * N);
        for (auto& v : X) v = xd(rng);
        for (auto& v : dY) v = xd(rng);
        if (!run_case(X, dY, go, G, M, K, N, "odd-kn")) return 1;
    }
    // perf shape
    {
        int G = 64, M = 32768, K = 1024, N = 512;
        std::vector<float> X((size_t)M * K), dY((size_t)M * N);
        for (auto& v : X) v = xd(rng);
        for (auto& v : dY) v = xd(rng);
        std::vector<int> go(G + 1);
        go[0] = 0;
        for (int g = 1; g <= G; g++) go[g] = go[g - 1] + M / G;   // uniform 512 rows
        if (!run_case(X, dY, go, G, M, K, N, "perf-shape")) return 1;
    }
    printf("moe-expert-weight-gradient: all ok\n");
    return 0;
}
