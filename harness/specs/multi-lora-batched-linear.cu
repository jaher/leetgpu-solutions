// Spec: Multi-LoRA batched linear (medium)
// LeetGPU challenge 133: y = xW + scale*(x A_a) B_a; a=-1 -> base only.
// Tolerance 2e-3 (fp32 GEMM accumulation).
// Perf: T=1024, K=N=4096, R=16, L=8.
// Signature: solve(x, W, A, B, adapter_ids, y, T, K, N, R, L, scale)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      const int* adapter_ids, float* y, int T, int K, int N, int R, int L,
                      float scale);

static bool run_case(const std::vector<float>& x, const std::vector<float>& W,
                     const std::vector<float>& A, const std::vector<float>& B,
                     const std::vector<int>& ids, int T, int K, int N, int R, int L,
                     float scale, const char* tag) {
    int* d_x = (int*)cuda_malloc_f((size_t)T * K);
    int* d_W = (int*)cuda_malloc_f((size_t)K * N);
    int* d_A = (int*)cuda_malloc_f((size_t)L * K * R);
    int* d_B = (int*)cuda_malloc_f((size_t)L * R * N);
    int* d_ids = cuda_malloc_i(T);
    int* d_y = (int*)cuda_malloc_f((size_t)T * N);
    cuda_memcpy_h2d(d_x, x.data(), (size_t)T * K * 4);
    cuda_memcpy_h2d(d_W, W.data(), (size_t)K * N * 4);
    cuda_memcpy_h2d(d_A, A.data(), (size_t)L * K * R * 4);
    cuda_memcpy_h2d(d_B, B.data(), (size_t)L * R * N * 4);
    cuda_memcpy_h2d(d_ids, ids.data(), T * 4);
    solve((float*)d_x, (float*)d_W, (float*)d_A, (float*)d_B, (int*)d_ids, (float*)d_y,
          T, K, N, R, L, scale);
    cuda_sync();
    std::vector<float> ref((size_t)T * N);
    for (int t = 0; t < T; t++) {
        int a = ids[t];
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (double)x[(size_t)t * K + k] * W[(size_t)k * N + n];
            if (a >= 0) {
                // (x A_a) B_a
                std::vector<double> z(R, 0.0);
                for (int r = 0; r < R; r++) {
                    double s = 0;
                    for (int k = 0; k < K; k++)
                        s += (double)x[(size_t)t * K + k] * A[((size_t)a * K + k) * R + r];
                    z[r] = s;
                }
                double s = 0;
                for (int r = 0; r < R; r++) s += z[r] * B[((size_t)a * R + r) * N + n];
                acc += scale * s;
            }
            ref[(size_t)t * N + n] = (float)acc;
        }
    }
    std::vector<float> got((size_t)T * N);
    cuda_memcpy_d2h(got.data(), d_y, (size_t)T * N * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s T=%d K=%d N=%d R=%d L=%d: %s", tag, T, K, N, R, L, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(67);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);

    // statement example (hand-checked)
    {
        std::vector<float> x = {1, 2, 3, 4, 1, 1};
        std::vector<float> W = {1, 0, 0, 1};
        std::vector<float> A = {1, 0, 0, 1};       // A0 = [1;0], A1 = [0;1] (K=2,R=1)
        std::vector<float> B = {1, 1, 1, -1};      // B0 = [1,1], B1 = [1,-1] (R=1,N=2)
        std::vector<int> ids = {0, 1, -1};
        std::vector<float> want = {1.5f, 2.5f, 5.0f, 2.0f, 1.0f, 1.0f};
        int* d_x = (int*)cuda_malloc_f(6); int* d_W = (int*)cuda_malloc_f(4);
        int* d_A = (int*)cuda_malloc_f(4); int* d_B = (int*)cuda_malloc_f(4);
        int* d_ids = cuda_malloc_i(3); int* d_y = (int*)cuda_malloc_f(6);
        cuda_memcpy_h2d(d_x, x.data(), 24); cuda_memcpy_h2d(d_W, W.data(), 16);
        cuda_memcpy_h2d(d_A, A.data(), 16); cuda_memcpy_h2d(d_B, B.data(), 16);
        cuda_memcpy_h2d(d_ids, ids.data(), 12);
        solve((float*)d_x, (float*)d_W, (float*)d_A, (float*)d_B, (int*)d_ids, (float*)d_y,
              3, 2, 2, 1, 2, 0.5f);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), d_y, 24);
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (fabsf(got[i] - want[i]) > 1e-4f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // all -1 (pure base GEMM)
    {
        int T = 4, K = 8, N = 6, R = 2, L = 2;
        std::vector<float> x((size_t)T * K), W((size_t)K * N), A((size_t)L * K * R), B((size_t)L * R * N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : W) v = xd(rng);
        for (auto& v : A) v = xd(rng);
        for (auto& v : B) v = xd(rng);
        std::vector<int> ids(T, -1);
        if (!run_case(x, W, A, B, ids, T, K, N, R, L, 0.25f, "all-base")) return 1;
    }
    // all same adapter, R=64 max
    {
        int T = 8, K = 32, N = 16, R = 64, L = 3;
        std::vector<float> x((size_t)T * K), W((size_t)K * N), A((size_t)L * K * R), B((size_t)L * R * N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : W) v = xd(rng);
        for (auto& v : A) v = xd(rng);
        for (auto& v : B) v = xd(rng);
        std::vector<int> ids(T, 2);
        if (!run_case(x, W, A, B, ids, T, K, N, R, L, 1.0f, "r64-one-adapter")) return 1;
    }
    // mixed adapters, odd K/N
    {
        int T = 7, K = 17, N = 13, R = 5, L = 4;
        std::vector<float> x((size_t)T * K), W((size_t)K * N), A((size_t)L * K * R), B((size_t)L * R * N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : W) v = xd(rng);
        for (auto& v : A) v = xd(rng);
        for (auto& v : B) v = xd(rng);
        std::vector<int> ids = {0, 1, 2, 3, -1, 1, 0};
        if (!run_case(x, W, A, B, ids, T, K, N, R, L, 0.7f, "odd-mixed")) return 1;
    }
    // perf shape
    {
        int T = 1024, K = 4096, N = 4096, R = 16, L = 8;
        std::vector<float> x((size_t)T * K), W((size_t)K * N), A((size_t)L * K * R), B((size_t)L * R * N);
        for (auto& v : x) v = xd(rng);
        for (auto& v : W) v = xd(rng);
        for (auto& v : A) v = xd(rng);
        for (auto& v : B) v = xd(rng);
        std::vector<int> ids(T);
        for (int t = 0; t < T; t++) ids[t] = (t % 3 == 0) ? -1 : (int)(rng() % L);
        if (!run_case(x, W, A, B, ids, T, K, N, R, L, 0.5f, "perf-shape")) return 1;
    }
    printf("multi-lora-batched-linear: all ok\n");
    return 0;
}
