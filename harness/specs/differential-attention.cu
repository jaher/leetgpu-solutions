// Spec: Differential attention (hard)
// LeetGPU challenge 148: causal dual-softmax attention, O = (A1 − λ_h·A2)·V over
// full 2d features, per-row RMS over 2d features, ×(1 − lambda_init).
// Q/K/V (S, H, 2D) fp32; lambdas (H,); eps 1e-5 inside the sqrt.
// Reference: CPU double. Tolerance 1e-3 + 1e-3 rel (platform atol/rtol) —
// fp32-class reference needed for long sequences (score chains at ±30 inputs).
// Perf: S=4096, H=32, d=64.
// Signature: solve(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, lambda_init)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V, const float* lambdas,
                      float* output, int seq_len, int num_heads, int head_dim, float lambda_init);

// full double reference (O(S²·H·D2) — small/medium cases)
static void ref_full(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, const std::vector<float>& lam,
                     std::vector<float>& out, int S, int H, int d, float lambda_init) {
    int D2 = 2 * d;
    double scale = 1.0 / sqrt((double)d);
    double eps = 1e-5;
    for (int h = 0; h < H; h++) {
        for (int i = 0; i < S; i++) {
            std::vector<double> s1(i + 1), s2(i + 1);
            double mx1 = -1e300, mx2 = -1e300;
            for (int t = 0; t <= i; t++) {
                double a1 = 0, a2 = 0;
                for (int c = 0; c < d; c++) {
                    a1 += (double)Q[((size_t)i * H + h) * D2 + c] * K[((size_t)t * H + h) * D2 + c];
                    a2 += (double)Q[((size_t)i * H + h) * D2 + d + c] * K[((size_t)t * H + h) * D2 + d + c];
                }
                s1[t] = a1 * scale; s2[t] = a2 * scale;
                if (s1[t] > mx1) mx1 = s1[t];
                if (s2[t] > mx2) mx2 = s2[t];
            }
            double L1 = 0, L2 = 0;
            for (int t = 0; t <= i; t++) { s1[t] = exp(s1[t] - mx1); s2[t] = exp(s2[t] - mx2); L1 += s1[t]; L2 += s2[t]; }
            std::vector<double> o(D2);
            double ss = 0;
            for (int c = 0; c < D2; c++) {
                double acc = 0;
                for (int t = 0; t <= i; t++) {
                    double vt = (c < d) ? V[((size_t)t * H + h) * D2 + c]
                                        : V[((size_t)t * H + h) * D2 + c];
                    acc += (s1[t] / L1 - (double)lam[h] * s2[t] / L2) * vt;
                }
                o[c] = acc;
                ss += acc * acc;
            }
            double inv = 1.0 / sqrt(ss / D2 + eps);
            for (int c = 0; c < D2; c++)
                out[((size_t)i * H + h) * D2 + c] = (float)(o[c] * inv * (1.0 - (double)lambda_init));
        }
    }
}

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, const std::vector<float>& lam,
                     int S, int H, int d, float lambda_init, const char* tag) {
    size_t n = (size_t)S * H * 2 * d;
    int* d_q = (int*)cuda_malloc_f(n);
    int* d_k = (int*)cuda_malloc_f(n);
    int* d_v = (int*)cuda_malloc_f(n);
    int* d_l = (int*)cuda_malloc_f(H);
    int* d_o = (int*)cuda_malloc_f(n);
    std::vector<float> g(n, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), n * 4);
    cuda_memcpy_h2d(d_q, Q.data(), n * 4);
    cuda_memcpy_h2d(d_k, K.data(), n * 4);
    cuda_memcpy_h2d(d_v, V.data(), n * 4);
    cuda_memcpy_h2d(d_l, lam.data(), H * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_l, (float*)d_o, S, H, d, lambda_init);
    cuda_sync();
    std::vector<float> ref(n);
    ref_full(Q, K, V, lam, ref, S, H, d, lambda_init);
    std::vector<float> got(n);
    cuda_memcpy_d2h(got.data(), d_o, n * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 1e-3f + 1e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s S=%d H=%d d=%d: %s", tag, S, H, d, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(148);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill = [&](std::vector<float>& v, float sc) { for (auto& x : v) x = sc * nd(rng); };
    // statement example (hand-checked output)
    {
        int S = 2, H = 1, d = 1;
        std::vector<float> Q = {1,0, 1,0};
        std::vector<float> K = {0,5, 1,7};
        std::vector<float> V = {2,0, 0,2};
        std::vector<float> lam = {0.5f};
        int* d_q = (int*)cuda_malloc_f(4); int* d_k = (int*)cuda_malloc_f(4);
        int* d_v = (int*)cuda_malloc_f(4); int* d_l = (int*)cuda_malloc_f(1);
        int* d_o = (int*)cuda_malloc_f(4);
        std::vector<float> g(4, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 16);
        cuda_memcpy_h2d(d_q, Q.data(), 16); cuda_memcpy_h2d(d_k, K.data(), 16);
        cuda_memcpy_h2d(d_v, V.data(), 16); cuda_memcpy_h2d(d_l, lam.data(), 4);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_l, (float*)d_o, S, H, d, 0.2f);
        cuda_sync();
        std::vector<float> got(4);
        cuda_memcpy_d2h(got.data(), d_o, 16);
        float want[4] = {1.1314f, 0.0f, 0.0445f, 1.1305f};
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 2e-3f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single token, negative lambda
    {
        int S = 1, H = 1, d = 1;
        std::vector<float> Q(S*H*2*d), K(S*H*2*d), V(S*H*2*d);
        fill(Q, 1.0f); fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam = {-0.5f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.3f, "single")) return 1;
    }
    // zero queries (uniform causal maps)
    {
        int S = 4, H = 2, d = 4;
        std::vector<float> Q((size_t)S*H*2*d, 0.0f), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam = {0.25f, 0.75f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.5f, "zero-q")) return 1;
    }
    // zero V (exact 0 rows, eps floor)
    {
        int S = 3, H = 2, d = 2;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d, 0.0f);
        fill(Q, 1.0f); fill(K, 1.0f);
        std::vector<float> lam = {0.5f, 0.5f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.5f, "zero-v")) return 1;
    }
    // tiny values (mean(O²) ~ eps)
    {
        int S = 6, H = 2, d = 4;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 1.0f); fill(K, 1.0f); fill(V, 1e-3f);
        FILE* f = fopen("/tmp/dadebug/tinyv.bin", "wb");
        fwrite(Q.data(), 4, Q.size(), f);
        fwrite(K.data(), 4, K.size(), f);
        fwrite(V.data(), 4, V.size(), f);
        fclose(f);
        std::vector<float> lam = {0.3f, 0.6f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.5f, "tiny-v")) return 1;
    }
    // sharp softmax (scores ±30)
    {
        int S = 3, H = 2, d = 2;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 6.0f); fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam = {0.8f, 0.1f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.5f, "sharp")) return 1;
    }
    // identical halves, lambda = 1 (exact zero output)
    {
        int S = 5, H = 2, d = 4;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 2.0f); fill(K, 1.0f); fill(V, 1.0f);
        for (int i = 0; i < S; i++)
            for (int h = 0; h < H; h++)
                for (int c = 0; c < 2 * d; c++)
                    Q[((size_t)i * H + h) * 2 * d + d + (c % d)] = Q[((size_t)i * H + h) * 2 * d + (c % d)];
        // simpler: copy half1 into half2 exactly
        for (int i = 0; i < S; i++)
            for (int h = 0; h < H; h++)
                for (int c = 0; c < d; c++) {
                    Q[((size_t)i * H + h) * 2 * d + d + c] = Q[((size_t)i * H + h) * 2 * d + c];
                    K[((size_t)i * H + h) * 2 * d + d + c] = K[((size_t)i * H + h) * 2 * d + c];
                }
        std::vector<float> lam = {1.0f, 1.0f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.6f, "identical")) return 1;
    }
    // very different half scales (K2 × 0.1 — pairing/split trap)
    {
        int S = 16, H = 4, d = 8;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 2.0f); fill(K, 1.0f); fill(V, 1.0f);
        for (size_t i = d; i < K.size(); i += 2 * d)
            for (int c = 0; c < d; c++) K[i + c] *= 0.1f;
        std::vector<float> lam = {0.2f, 0.4f, 0.6f, 0.9f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.5f, "halvescale")) return 1;
    }
    // per-head lambdas spread (-1..1), large lambda_init
    {
        int S = 32, H = 8, d = 16;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 1.0f); fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam = {-1.0f, -0.3f, 0.0f, 0.2f, 0.45f, 0.7f, 0.9f, 1.0f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.8f, "lam-spread")) return 1;
    }
    // layout trap: S != H, non-pow2
    {
        int S = 30, H = 3, d = 8;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 1.5f); fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam = {0.3f, 0.5f, 0.7f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.1f, "layout")) return 1;
    }
    {
        int S = 255, H = 4, d = 64;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 1.0f); fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam = {0.2f, 0.4f, 0.6f, 0.8f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.35f, "S255")) return 1;
    }
    // D2=256 template bucket (d=128)
    {
        int S = 40, H = 2, d = 128;
        std::vector<float> Q((size_t)S*H*2*d), K((size_t)S*H*2*d), V((size_t)S*H*2*d);
        fill(Q, 1.0f); fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam = {0.4f, 0.6f};
        if (!run_case(Q, K, V, lam, S, H, d, 0.2f, "d128")) return 1;
    }
    // perf shape S=4096, H=32, d=64 — sampled cells (full ref is 4096²·32·128)
    {
        int S = 4096, H = 32, d = 64;
        int D2 = 2 * d;
        std::vector<float> Q((size_t)S*H*D2), K((size_t)S*H*D2), V((size_t)S*H*D2);
        fill(Q, 1.0f); fill(K, 1.0f); fill(V, 1.0f);
        std::vector<float> lam(H);
        for (int h = 0; h < H; h++) lam[h] = 0.2f + 0.6f * (rng() % 1000) / 1000.0f;
        int* d_q = (int*)cuda_malloc_f((size_t)S*H*D2);
        int* d_k = (int*)cuda_malloc_f((size_t)S*H*D2);
        int* d_v = (int*)cuda_malloc_f((size_t)S*H*D2);
        int* d_l = (int*)cuda_malloc_f(H);
        int* d_o = (int*)cuda_malloc_f((size_t)S*H*D2);
        cuda_memcpy_h2d(d_q, Q.data(), (size_t)S*H*D2*4);
        cuda_memcpy_h2d(d_k, K.data(), (size_t)S*H*D2*4);
        cuda_memcpy_h2d(d_v, V.data(), (size_t)S*H*D2*4);
        cuda_memcpy_h2d(d_l, lam.data(), H * 4);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_l, (float*)d_o, S, H, d, 0.8f);
        cuda_sync();
        std::vector<float> got((size_t)S*H*D2);
        cuda_memcpy_d2h(got.data(), d_o, (size_t)S*H*D2*4);
        // sampled rows against a double reference
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        int rows[5] = {0, 1, 63, 2000, 4095};
        for (int ri = 0; ri < 5; ri++) {
            int i = rows[ri];
            std::vector<double> s1(i + 1), s2(i + 1);
            double mx1 = -1e300, mx2 = -1e300;
            for (int t = 0; t <= i; t++) {
                double a1 = 0, a2 = 0;
                for (int c = 0; c < d; c++) {
                    a1 += (double)Q[((size_t)i * H + 0) * D2 + c] * K[((size_t)t * H + 0) * D2 + c];
                    a2 += (double)Q[((size_t)i * H + 0) * D2 + d + c] * K[((size_t)t * H + 0) * D2 + d + c];
                }
                s1[t] = a1 / sqrt((double)d); s2[t] = a2 / sqrt((double)d);
                if (s1[t] > mx1) mx1 = s1[t];
                if (s2[t] > mx2) mx2 = s2[t];
            }
            double L1 = 0, L2 = 0;
            for (int t = 0; t <= i; t++) { s1[t] = exp(s1[t] - mx1); s2[t] = exp(s2[t] - mx2); L1 += s1[t]; L2 += s2[t]; }
            double ss = 0;
            std::vector<float> want(D2);
            for (int c = 0; c < D2; c++) {
                double acc = 0;
                for (int t = 0; t <= i; t++)
                    acc += (s1[t] / L1 - (double)lam[0] * s2[t] / L2) * V[((size_t)t * H + 0) * D2 + c];
                ss += acc * acc;
                want[c] = (float)(acc / sqrt(ss / D2 + 1e-5) * 0.2);  // provisional — fix below
            }
            (void)want;
            // recompute with the final rms (two passes since ss depends on all c)
            double inv = 1.0 / sqrt(ss / D2 + 1e-5);
            for (int c = 0; c < D2; c++) {
                double acc = 0;
                for (int t = 0; t <= i; t++)
                    acc += (s1[t] / L1 - (double)lam[0] * s2[t] / L2) * V[((size_t)t * H + 0) * D2 + c];
                float w = (float)(acc * inv * 0.2);
                float df = fabsf(got[((size_t)i * H + 0) * D2 + c] - w);
                if (df > 1e-3f + 1e-3f * fabsf(w)) {
                    if (first == SIZE_MAX) first = ((size_t)i * H + 0) * D2 + c;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s S=%d H=%d d=%d (5 rows, h=0): %s", "perf-shape", S, H, d, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] worst %g)", bad, first, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("differential-attention: all ok\n");
    return 0;
}
