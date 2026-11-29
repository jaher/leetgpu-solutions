// Spec: Multi-head cross-attention (hard)
// LeetGPU challenge 26: non-causal SDPA, Q (M,H,D), K/V (N,H,D), layout
// (position, head, dim). Reference: CPU double. Tolerance 2e-3 + 2e-3 rel
// (fp32 flash chain).
// Perf: M=1024, N=2048, H=16, D=128.
// Signature: solve(Q, K, V, output, M, N, H, D)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int N, int H, int D);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, int M, int N, int H, int D,
                     const char* tag) {
    size_t qn = (size_t)M * H * D, kn = (size_t)N * H * D;
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_k = (int*)cuda_malloc_f(kn);
    int* d_v = (int*)cuda_malloc_f(kn);
    int* d_o = (int*)cuda_malloc_f(qn);
    std::vector<float> g(qn, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), qn * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_k, K.data(), kn * 4);
    cuda_memcpy_h2d(d_v, V.data(), kn * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, M, N, H, D);
    cuda_sync();
    double scale = 1.0 / sqrt((double)D);
    std::vector<float> ref(qn);
    for (int h = 0; h < H; h++)
        for (int m = 0; m < M; m++) {
            std::vector<double> sc(N);
            double mx = -1e30;
            for (int n = 0; n < N; n++) {
                double acc = 0;
                for (int d = 0; d < D; d++)
                    acc += (double)Q[((size_t)m * H + h) * D + d] *
                           K[((size_t)n * H + h) * D + d];
                sc[n] = acc * scale;
                if (sc[n] > mx) mx = sc[n];
            }
            double L = 0;
            for (int n = 0; n < N; n++) { sc[n] = exp(sc[n] - mx); L += sc[n]; }
            for (int d = 0; d < D; d++) {
                double acc = 0;
                for (int n = 0; n < N; n++)
                    acc += sc[n] * V[((size_t)n * H + h) * D + d];
                ref[((size_t)m * H + h) * D + d] = (float)(acc / L);
            }
        }
    std::vector<float> got(qn);
    cuda_memcpy_d2h(got.data(), d_o, qn * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d N=%d H=%d D=%d: %s", tag, M, N, H, D, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(26);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example (hand-checked values)
    {
        int M = 2, N = 3, H = 2, D = 2;
        // layout (pos, head, dim)
        std::vector<float> Q = {1,0, 0,1,   0,1, 1,0};   // (pos,head,dim)
        std::vector<float> K = {1,0, 0,1,   0,1, 1,0,   1,1, 1,1};
        std::vector<float> V = {1,2, 7,8,   3,4, 9,10,   5,6, 11,12};
        int* d_q = (int*)cuda_malloc_f(8);
        int* d_k = (int*)cuda_malloc_f(12);
        int* d_v = (int*)cuda_malloc_f(12);
        int* d_o = (int*)cuda_malloc_f(8);
        std::vector<float> g(8, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 32);
        cuda_memcpy_h2d(d_q, Q.data(), 32);
        cuda_memcpy_h2d(d_k, K.data(), 48);
        cuda_memcpy_h2d(d_v, V.data(), 48);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, M, N, H, D);
        cuda_sync();
        std::vector<float> got(8);
        cuda_memcpy_d2h(got.data(), d_o, 32);
        // layout (pos, head, dim): got[(m*H + h)*D + d]
        float want[8] = {3.0f, 4.0f,      // pos0 h0
                         9.0f, 10.0f,     // pos0 h1
                         3.4067f, 4.4067f,// pos1 h0
                         9.4067f, 10.4067f};// pos1 h1
        bool ok = true;
        for (int i = 0; i < 8; i++) {
            if (fabsf(got[i] - want[i]) > 2e-3f) { printf("example [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // M=1, N=1: softmax over single key -> output = V
    {
        int M = 1, N = 1, H = 2, D = 4;
        std::vector<float> Q((size_t)M*H*D), K((size_t)N*H*D), V((size_t)N*H*D);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, N, H, D, "single-key")) return 1;
    }
    // M=1, N=4096 (max keys, single query row)
    {
        int M = 1, N = 4096, H = 2, D = 16;
        std::vector<float> Q((size_t)M*H*D), K((size_t)N*H*D), V((size_t)N*H*D);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, N, H, D, "one-query")) return 1;
    }
    // odd D (scalar fallback)
    {
        int M = 8, N = 16, H = 2, D = 7;
        std::vector<float> Q((size_t)M*H*D), K((size_t)N*H*D), V((size_t)N*H*D);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, N, H, D, "odd-D")) return 1;
    }
    // D=256 max, H=64 max (small M,N to keep CPU ref cheap)
    {
        int M = 4, N = 8, H = 64, D = 256;
        std::vector<float> Q((size_t)M*H*D), K((size_t)N*H*D), V((size_t)N*H*D);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, N, H, D, "max-HD")) return 1;
    }
    // moderate
    {
        int M = 64, N = 128, H = 4, D = 32;
        std::vector<float> Q((size_t)M*H*D), K((size_t)N*H*D), V((size_t)N*H*D);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        if (!run_case(Q, K, V, M, N, H, D, "moderate")) return 1;
    }
    // perf shape M=1024, N=2048, H=16, D=128 — sampled rows
    {
        int M = 1024, N = 2048, H = 16, D = 128;
        std::vector<float> Q((size_t)M*H*D), K((size_t)N*H*D), V((size_t)N*H*D);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        int* d_q = (int*)cuda_malloc_f(Q.size());
        int* d_k = (int*)cuda_malloc_f(K.size());
        int* d_v = (int*)cuda_malloc_f(V.size());
        int* d_o = (int*)cuda_malloc_f(Q.size());
        cuda_memcpy_h2d(d_q, Q.data(), Q.size() * 4);
        cuda_memcpy_h2d(d_k, K.data(), K.size() * 4);
        cuda_memcpy_h2d(d_v, V.data(), V.size() * 4);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, M, N, H, D);
        cuda_sync();
        std::vector<float> got(Q.size());
        cuda_memcpy_d2h(got.data(), d_o, Q.size() * 4);
        double scale = 1.0 / sqrt((double)D);
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        // sample 8 rows x all heads x all dims
        for (int m = 0; m < M; m += 128)
            for (int h = 0; h < H; h++) {
                std::vector<double> sc(N);
                double mx = -1e30;
                for (int n = 0; n < N; n++) {
                    double acc = 0;
                    for (int d = 0; d < D; d++)
                        acc += (double)Q[((size_t)m * H + h) * D + d] *
                               K[((size_t)n * H + h) * D + d];
                    sc[n] = acc * scale;
                    if (sc[n] > mx) mx = sc[n];
                }
                double L = 0;
                for (int n = 0; n < N; n++) { sc[n] = exp(sc[n] - mx); L += sc[n]; }
                for (int d = 0; d < D; d++) {
                    double acc = 0;
                    for (int n = 0; n < N; n++)
                        acc += sc[n] * V[((size_t)n * H + h) * D + d];
                    float want = (float)(acc / L);
                    float df = fabsf(got[((size_t)m * H + h) * D + d] - want);
                    if (df > 2e-3f + 2e-3f * fabsf(want)) {
                        if (first == SIZE_MAX) first = ((size_t)m * H + h) * D + d;
                        bad++; if (df > worst) worst = df;
                    }
                }
            }
        bool ok = bad == 0;
        printf("%-12s M=%d N=%d H=%d D=%d (8 rows): %s", "perf-shape", M, N, H, D, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d worst %g)", bad, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("multi-head-cross-attention: all ok\n");
    return 0;
}
