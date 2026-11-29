// Spec: Gated attention (hard)
// LeetGPU challenge 147: causal MHSDPA with per-head sigmoid gate from X·W_g.
// output_j = head_j ⊙ sigmoid(G_j), G = X·W_g.
// Reference: CPU double. Tolerance 2e-3 + 2e-3 rel.
// Perf: M=4096, d_model=512, h=8.
// Signature: solve(Q, K, V, X, W_g, output, M, d_model, h)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* Q, const float* K, const float* V,
                      const float* X, const float* W_g, float* output,
                      int M, int d_model, int h);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, const std::vector<float>& X,
                     const std::vector<float>& Wg, int M, int C, int h,
                     const char* tag) {
    size_t n = (size_t)M * C;
    size_t wn = (size_t)C * C;   // W_g is (d_model, d_model) — NOT M*C
    int* d_q = (int*)cuda_malloc_f(n);
    int* d_k = (int*)cuda_malloc_f(n);
    int* d_v = (int*)cuda_malloc_f(n);
    int* d_x = (int*)cuda_malloc_f(n);
    int* d_w = (int*)cuda_malloc_f(wn);
    int* d_o = (int*)cuda_malloc_f(n);
    std::vector<float> g(n, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), n * 4);
    cuda_memcpy_h2d(d_q, Q.data(), n * 4);
    cuda_memcpy_h2d(d_k, K.data(), n * 4);
    cuda_memcpy_h2d(d_v, V.data(), n * 4);
    cuda_memcpy_h2d(d_x, X.data(), n * 4);
    cuda_memcpy_h2d(d_w, Wg.data(), wn * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_x, (float*)d_w,
          (float*)d_o, M, C, h);
    cuda_sync();
    int dk = C / h;
    double scale = 1.0 / sqrt((double)dk);
    // double reference
    std::vector<double> G(n);
    for (int m = 0; m < M; m++)
        for (int c = 0; c < C; c++) {
            double acc = 0;
            for (int k = 0; k < C; k++)
                acc += (double)X[(size_t)m * C + k] * Wg[(size_t)k * C + c];
            G[(size_t)m * C + c] = acc;
        }
    std::vector<float> ref(n);
    for (int hh = 0; hh < h; hh++) {
        int off = hh * dk;
        for (int m = 0; m < M; m++) {
            std::vector<double> sc(m + 1);
            double mx = -1e30;
            for (int j = 0; j <= m; j++) {
                double acc = 0;
                for (int c = 0; c < dk; c++)
                    acc += (double)Q[(size_t)m * C + off + c] * K[(size_t)j * C + off + c];
                sc[j] = acc * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            double L = 0;
            for (int j = 0; j <= m; j++) { sc[j] = exp(sc[j] - mx); L += sc[j]; }
            for (int c = 0; c < dk; c++) {
                double acc = 0;
                for (int j = 0; j <= m; j++)
                    acc += sc[j] * V[(size_t)j * C + off + c];
                double gate = 1.0 / (1.0 + exp(-G[(size_t)m * C + off + c]));
                ref[(size_t)m * C + off + c] = (float)(acc / L * gate);
            }
        }
    }
    std::vector<float> got(n);
    cuda_memcpy_d2h(got.data(), d_o, n * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d C=%d h=%d: %s", tag, M, C, h, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(147);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example (M=3, C=4, h=2 — hand-checked values in the statement)
    {
        int M = 3, C = 4, h = 2;
        std::vector<float> X = {1,0,2,1, 0,1,1,2, 2,1,0,1};
        std::vector<float> Wg = {1,0,-1,0, 0,1,0,-1, 1,1,0,0, 0,0,1,1};
        std::vector<float> Q = {1,2,0,1, 0,1,2,0, 1,0,1,2};
        std::vector<float> K = {2,0,1,1, 1,1,0,2, 0,2,1,0};
        std::vector<float> V = {1,2,3,4, 5,6,7,8, 9,10,11,12};
        int* d_q = (int*)cuda_malloc_f(12); int* d_k = (int*)cuda_malloc_f(12);
        int* d_v = (int*)cuda_malloc_f(12); int* d_x = (int*)cuda_malloc_f(12);
        int* d_w = (int*)cuda_malloc_f(16); int* d_o = (int*)cuda_malloc_f(12);
        std::vector<float> g(12, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 48);
        cuda_memcpy_h2d(d_q, Q.data(), 48); cuda_memcpy_h2d(d_k, K.data(), 48);
        cuda_memcpy_h2d(d_v, V.data(), 48); cuda_memcpy_h2d(d_x, X.data(), 48);
        cuda_memcpy_h2d(d_w, Wg.data(), 64);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_x, (float*)d_w,
              (float*)d_o, M, C, h);
        cuda_sync();
        std::vector<float> got(12);
        cuda_memcpy_d2h(got.data(), d_o, 48);
        float want[12] = {0.9525741f, 1.7615942f, 1.5f, 2.9242343f,
                          2.6895983f, 4.1212902f, 3.3314223f, 3.4961277f,
                          2.8680652f, 3.1115429f, 1.6336840f, 3.5372488f};
        bool ok = true;
        for (int i = 0; i < 12; i++)
            if (fabsf(got[i] - want[i]) > 2e-3f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // M=1 (causal = self only)
    {
        int M = 1, C = 16, h = 2;
        std::vector<float> Q(M*C), K(M*C), V(M*C), X(M*C), Wg(C*C);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        for (auto& v : X) v = nd(rng);
        for (auto& v : Wg) v = 0.3f * nd(rng);
        if (!run_case(Q, K, V, X, Wg, M, C, h, "single")) return 1;
    }
    // partial blocks M=5..9 (the #26/#53 lesson)
    for (int M = 5; M <= 9; M += 2) {
        int C = 32, h = 4;
        std::vector<float> Q((size_t)M*C), K((size_t)M*C), V((size_t)M*C), X((size_t)M*C), Wg((size_t)C*C);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        for (auto& v : X) v = nd(rng);
        for (auto& v : Wg) v = 0.3f * nd(rng);
        char tag[16];
        snprintf(tag, sizeof tag, "M%d", M);
        if (!run_case(Q, K, V, X, Wg, M, C, h, tag)) return 1;
    }
    // h=1 (single head), h=8 max
    {
        int M = 16, C = 64, h = 1;
        std::vector<float> Q((size_t)M*C), K((size_t)M*C), V((size_t)M*C), X((size_t)M*C), Wg((size_t)C*C);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        for (auto& v : X) v = nd(rng);
        for (auto& v : Wg) v = 0.3f * nd(rng);
        if (!run_case(Q, K, V, X, Wg, M, C, h, "h1")) return 1;
        h = 8;
        std::vector<float> Q2((size_t)M*C), K2((size_t)M*C), V2((size_t)M*C), X2((size_t)M*C);
        for (auto& v : Q2) v = nd(rng);
        for (auto& v : K2) v = nd(rng);
        for (auto& v : V2) v = nd(rng);
        for (auto& v : X2) v = nd(rng);
        if (!run_case(Q2, K2, V2, X2, Wg, M, C, h, "h8")) return 1;
    }
    // moderate
    {
        int M = 256, C = 128, h = 4;
        std::vector<float> Q((size_t)M*C), K((size_t)M*C), V((size_t)M*C), X((size_t)M*C), Wg((size_t)C*C);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        for (auto& v : X) v = nd(rng);
        for (auto& v : Wg) v = 0.3f * nd(rng);
        if (!run_case(Q, K, V, X, Wg, M, C, h, "moderate")) return 1;
    }
    // perf shape M=4096, C=512, h=8 — sampled rows
    {
        int M = 4096, C = 512, h = 8;
        std::vector<float> Q((size_t)M*C), K((size_t)M*C), V((size_t)M*C), X((size_t)M*C), Wg((size_t)C*C);
        for (auto& v : Q) v = nd(rng);
        for (auto& v : K) v = nd(rng);
        for (auto& v : V) v = nd(rng);
        for (auto& v : X) v = nd(rng);
        for (auto& v : Wg) v = 0.3f * nd(rng);
        size_t n = (size_t)M * C;
        size_t wn = (size_t)C * C;
        int* d_q = (int*)cuda_malloc_f(n); int* d_k = (int*)cuda_malloc_f(n);
        int* d_v = (int*)cuda_malloc_f(n); int* d_x = (int*)cuda_malloc_f(n);
        int* d_w = (int*)cuda_malloc_f(wn); int* d_o = (int*)cuda_malloc_f(n);
        cuda_memcpy_h2d(d_q, Q.data(), n*4); cuda_memcpy_h2d(d_k, K.data(), n*4);
        cuda_memcpy_h2d(d_v, V.data(), n*4); cuda_memcpy_h2d(d_x, X.data(), n*4);
        cuda_memcpy_h2d(d_w, Wg.data(), wn*4);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_x, (float*)d_w,
              (float*)d_o, M, C, h);
        cuda_sync();
        std::vector<float> got(n);
        cuda_memcpy_d2h(got.data(), d_o, n * 4);
        int dk = C / h;
        double scale = 1.0 / sqrt((double)dk);
        // reference: sampled rows, full prefix attention
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        int rows[6] = {0, 1, 63, 500, 2000, 4095};
        for (int ri = 0; ri < 6; ri++) {
            int m = rows[ri];
            // G row
            std::vector<double> Grow(C);
            for (int c = 0; c < C; c++) {
                double acc = 0;
                for (int k = 0; k < C; k++)
                    acc += (double)X[(size_t)m * C + k] * Wg[(size_t)k * C + c];
                Grow[c] = acc;
            }
            for (int hh = 0; hh < h; hh++) {
                int off = hh * dk;
                std::vector<double> sc(m + 1);
                double mx = -1e30;
                for (int j = 0; j <= m; j++) {
                    double acc = 0;
                    for (int c = 0; c < dk; c++)
                        acc += (double)Q[(size_t)m * C + off + c] * K[(size_t)j * C + off + c];
                    sc[j] = acc * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double L = 0;
                for (int j = 0; j <= m; j++) { sc[j] = exp(sc[j] - mx); L += sc[j]; }
                for (int c = 0; c < dk; c++) {
                    double acc = 0;
                    for (int j = 0; j <= m; j++)
                        acc += sc[j] * V[(size_t)j * C + off + c];
                    double gate = 1.0 / (1.0 + exp(-Grow[off + c]));
                    float want = (float)(acc / L * gate);
                    float df = fabsf(got[(size_t)m * C + off + c] - want);
                    if (df > 2e-3f + 2e-3f * fabsf(want)) {
                        if (first == SIZE_MAX) first = (size_t)m * C + off + c;
                        bad++; if (df > worst) worst = df;
                    }
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s M=%d C=%d h=%d (6 rows): %s", "perf-shape", M, C, h, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d first=[%zu] worst %g)", bad, first, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("gated-attention: all ok\n");
    return 0;
}
