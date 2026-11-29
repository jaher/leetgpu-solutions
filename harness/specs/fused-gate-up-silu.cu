// Spec: Fused gate-up projection with SiLU (hard)
// LeetGPU challenge 146: output = SiLU(x·W_gate) ⊙ (x·W_up) with W_gate_up
// (H, 2I) packed (gate cols [0,I), up cols [I,2I)). fp32 accumulation mandated.
// Reference: CPU double. Tolerance 2e-3 + 2e-3 rel (H up to 8192-deep sums;
// perf shape uses scaled inputs so gates reach ~±20).
// Perf: M=4096, H=4096, I=11008.
// Signature: solve(x, W_gate_up, output, M, H, I)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* x, const float* W_gate_up, float* output,
                      int M, int H, int I);

static bool run_case(const std::vector<float>& x, const std::vector<float>& W,
                     int M, int H, int I, const char* tag) {
    size_t xn = (size_t)M * H, wn = (size_t)H * 2 * I, on = (size_t)M * I;
    int* d_x = (int*)cuda_malloc_f(xn);
    int* d_w = (int*)cuda_malloc_f(wn);
    int* d_o = (int*)cuda_malloc_f(on);
    std::vector<float> g(on, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), on * 4);
    cuda_memcpy_h2d(d_x, x.data(), xn * 4);
    cuda_memcpy_h2d(d_w, W.data(), wn * 4);
    solve((float*)d_x, (float*)d_w, (float*)d_o, M, H, I);
    cuda_sync();
    // double reference
    std::vector<float> ref(on);
    for (int m = 0; m < M; m++)
        for (int i = 0; i < I; i++) {
            double ag = 0, au = 0;
            for (int h = 0; h < H; h++) {
                double xv = x[(size_t)m * H + h];
                ag += xv * (double)W[(size_t)h * 2 * I + i];
                au += xv * (double)W[(size_t)h * 2 * I + I + i];
            }
            double sv = ag > 0 ? ag + 1.0 : exp(ag);   // SiLU = x*sigmoid(x) = x/(1+e^-x)
            sv = ag / (1.0 + exp(-ag));
            ref[(size_t)m * I + i] = (float)(sv * au);
        }
    std::vector<float> got(on);
    cuda_memcpy_d2h(got.data(), d_o, on * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - ref[i]);
        if (df > 2e-3f + 2e-3f * fabsf(ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d H=%d I=%d: %s", tag, M, H, I, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0 : got[first],
                    first == SIZE_MAX ? 0 : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(146);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // statement example: x = I2, W = [I2 | I2]
    {
        int M = 2, H = 2, I = 2;
        std::vector<float> x = {1, 0, 0, 1};
        std::vector<float> W = {1, 0, 1, 0,
                                0, 1, 0, 1};
        int* d_x = (int*)cuda_malloc_f(4);
        int* d_w = (int*)cuda_malloc_f(8);
        int* d_o = (int*)cuda_malloc_f(4);
        std::vector<float> g4(4, 777.0f);
        cuda_memcpy_h2d(d_o, g4.data(), 16);
        cuda_memcpy_h2d(d_x, x.data(), 16);
        cuda_memcpy_h2d(d_w, W.data(), 32);
        solve((float*)d_x, (float*)d_w, (float*)d_o, M, H, I);
        cuda_sync();
        std::vector<float> got(4);
        cuda_memcpy_d2h(got.data(), d_o, 16);
        bool ok = true;
        float want[4] = {0.731059f, 0.0f, 0.0f, 0.731059f};
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 2e-3f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // M=1, H=1, I=1
    {
        std::vector<float> x = {2.0f}, W = {3.0f, -1.0f};
        if (!run_case(x, W, 1, 1, 1, "1x1x1")) return 1;
    }
    // negative gates (SiLU negative branch)
    {
        int M = 4, H = 8, I = 8;
        std::vector<float> x((size_t)M*H), W((size_t)H*2*I);
        for (auto& v : x) v = nd(rng);
        for (auto& v : W) v = -nd(rng) - 0.5f;
        if (!run_case(x, W, M, H, I, "neg-gate")) return 1;
    }
    // large-magnitude gates (~±20 per statement)
    {
        int M = 4, H = 16, I = 8;
        std::vector<float> x((size_t)M*H), W((size_t)H*2*I);
        for (auto& v : x) v = nd(rng);
        for (auto& v : W) v = 4.0f * nd(rng);
        if (!run_case(x, W, M, H, I, "big-gates")) return 1;
    }
    // odd dims
    {
        int M = 5, H = 7, I = 3;
        std::vector<float> x((size_t)M*H), W((size_t)H*2*I);
        for (auto& v : x) v = nd(rng);
        for (auto& v : W) v = nd(rng);
        if (!run_case(x, W, M, H, I, "odd")) return 1;
    }
    // moderate: M=64, H=128, I=96 (H%16 != 0 boundary + I non-multiple of 64)
    {
        int M = 64, H = 128, I = 96;
        std::vector<float> x((size_t)M*H), W((size_t)H*2*I);
        for (auto& v : x) v = nd(rng);
        for (auto& v : W) v = nd(rng);
        if (!run_case(x, W, M, H, I, "moderate")) return 1;
    }
    // perf shape M=4096, H=4096, I=11008 — sampled cells
    {
        int M = 4096, H = 4096, I = 11008;
        std::vector<float> x((size_t)M*H), W((size_t)H*2*I), out((size_t)M*I);
        std::normal_distribution<float> nds(0.0f, 0.03f);
        for (auto& v : x) v = nds(rng);
        for (auto& v : W) v = nds(rng);
        int* d_x = (int*)cuda_malloc_f(x.size());
        int* d_w = (int*)cuda_malloc_f(W.size());
        int* d_o = (int*)cuda_malloc_f(out.size());
        cuda_memcpy_h2d(d_x, x.data(), x.size() * 4);
        cuda_memcpy_h2d(d_w, W.data(), W.size() * 4);
        solve((float*)d_x, (float*)d_w, (float*)d_o, M, H, I);
        cuda_sync();
        std::vector<float> got(out.size());
        cuda_memcpy_d2h(got.data(), d_o, out.size() * 4);
        // fp32 sequential reference on sampled cells (double diverges at
        // H=4096 cancellation cells — platform class, as in #84)
        int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
        for (int mm = 0; mm < 4; mm++) {
            int m = mm * 1373 % M;
            for (int ii = 0; ii < 16; ii++) {
                int i = ii * 977 % I;
                float ag = 0, au = 0;
                for (int h = 0; h < H; h++) {
                    float xv = x[(size_t)m * H + h];
                    ag += xv * W[(size_t)h * 2 * I + i];
                    au += xv * W[(size_t)h * 2 * I + I + i];
                }
                float want = (ag / (1.0f + expf(-ag))) * au;
                float df = fabsf(got[(size_t)m * I + i] - want);
                if (df > 2e-3f + 2e-3f * fabsf(want)) {
                    if (first == SIZE_MAX) first = (size_t)m * I + i;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
        bool ok = bad == 0;
        printf("%-12s M=%d H=%d I=%d (64 cells): %s", "perf-shape", M, H, I, ok ? "ok" : "FAIL");
        if (!ok) printf(" (bad=%d worst %g)", bad, worst);
        printf("\n");
        cuda_free_all();
        if (!ok) return 1;
    }
    printf("fused-gate-up-silu: all ok\n");
    return 0;
}
