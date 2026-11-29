// Spec: Split-KV Attention Reduction (medium)
// LeetGPU challenge 128: merge Flash-Decoding partials with the log-sum-exp trick.
// partial_out (S,H,D), partial_lse (S,H) -> output (H,D). Tolerance 1e-5.
// Perf: S=128, H=64, D=128.
// Signature: solve(partial_out, partial_lse, output, num_splits, num_heads, head_dim)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

extern "C" void solve(const float* partial_out, const float* partial_lse, float* output,
                      int num_splits, int num_heads, int head_dim);

static bool run_case(const std::vector<float>& po, const std::vector<float>& pl,
                     int S, int H, int D, const char* tag) {
    int* d_po = (int*)cuda_malloc_f((size_t)S * H * D);
    int* d_pl = (int*)cuda_malloc_f((size_t)S * H);
    int* d_out = (int*)cuda_malloc_f((size_t)H * D);
    cuda_memcpy_h2d(d_po, po.data(), (size_t)S * H * D * 4);
    cuda_memcpy_h2d(d_pl, pl.data(), (size_t)S * H * 4);
    solve((float*)d_po, (float*)d_pl, (float*)d_out, S, H, D);
    cuda_sync();
    std::vector<float> ref((size_t)H * D);
    for (int h = 0; h < H; h++) {
        double mh = -1e300;
        for (int s = 0; s < S; s++) mh = fmax(mh, (double)pl[(size_t)s * H + h]);
        double total = 0;
        for (int s = 0; s < S; s++) total += exp((double)pl[(size_t)s * H + h] - mh);
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int s = 0; s < S; s++)
                acc += exp((double)pl[(size_t)s * H + h] - mh) * po[((size_t)s * H + h) * D + d];
            ref[(size_t)h * D + d] = (float)(acc / total);
        }
    }
    std::vector<float> got((size_t)H * D);
    cuda_memcpy_d2h(got.data(), d_out, (size_t)H * D * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float df = fabsf(got[i] - (float)ref[i]);
        if (df > 1e-5f + 1e-5f * fabsf((float)ref[i])) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s S=%d H=%d D=%d: %s", tag, S, H, D, ok ? "ok" : "FAIL");
    if (!ok) printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
                    first == SIZE_MAX ? 0.f : got[first], first == SIZE_MAX ? 0.f : ref[first], worst);
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> od(-5.0f, 5.0f);
    std::uniform_real_distribution<float> ld(-10.0f, 10.0f);

    // statement example (hand-checked): head 0 equal lse -> 50/50; head 1 ln3 vs 0
    {
        int S = 2, H = 2, D = 2;
        std::vector<float> po = {1, 2, 4, 0,   3, 4, 0, 8};
        std::vector<float> pl = {0.0f, logf(3.0f), 0.0f, 0.0f};
        // pl is (S,H): split0 = [0, ln3], split1 = [0, 0]
        int* d_po = (int*)cuda_malloc_f(8);
        int* d_pl = (int*)cuda_malloc_f(4);
        int* d_out = (int*)cuda_malloc_f(4);
        cuda_memcpy_h2d(d_po, po.data(), 32);
        cuda_memcpy_h2d(d_pl, pl.data(), 16);
        solve((float*)d_po, (float*)d_pl, (float*)d_out, S, H, D);
        cuda_sync();
        std::vector<float> want = {2, 3, 3, 2}, got(4);
        cuda_memcpy_d2h(got.data(), d_out, 16);
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 1e-5f) { printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single split: identity (weights all exp(0)=1)
    {
        int S = 1, H = 3, D = 4;
        std::vector<float> po((size_t)S * H * D), pl((size_t)S * H, 2.5f);
        for (auto& x : po) x = od(rng);
        if (!run_case(po, pl, S, H, D, "single-split")) return 1;
    }
    // extreme magnitude spread (overflow would break without max subtraction)
    {
        int S = 4, H = 2, D = 8;
        std::vector<float> po((size_t)S * H * D), pl((size_t)S * H);
        for (auto& x : po) x = od(rng);
        std::vector<float> lv = {80.0f, -80.0f, 0.0f, 40.0f};
        for (int s = 0; s < S; s++) for (int h = 0; h < H; h++) pl[(size_t)s * H + h] = lv[s] + h;
        if (!run_case(po, pl, S, H, D, "spread-80")) return 1;
    }
    // all -inf lse except one (degenerate: one dominant split)
    {
        int S = 8, H = 1, D = 16;
        std::vector<float> po((size_t)S * H * D), pl((size_t)S * H, -1e30f);
        for (auto& x : po) x = od(rng);
        pl[5] = 3.0f;
        if (!run_case(po, pl, S, H, D, "dominant")) return 1;
    }
    // non-pow2 dims
    {
        int S = 37, H = 5, D = 33;
        std::vector<float> po((size_t)S * H * D), pl((size_t)S * H);
        for (auto& x : po) x = od(rng);
        for (auto& x : pl) x = ld(rng);
        if (!run_case(po, pl, S, H, D, "odd-dims")) return 1;
    }
    // perf shape
    {
        int S = 128, H = 64, D = 128;
        std::vector<float> po((size_t)S * H * D), pl((size_t)S * H);
        for (auto& x : po) x = od(rng);
        for (auto& x : pl) x = ld(rng);
        if (!run_case(po, pl, S, H, D, "perf-shape")) return 1;
    }
    printf("split-kv-attention-reduction: all ok\n");
    return 0;
}
