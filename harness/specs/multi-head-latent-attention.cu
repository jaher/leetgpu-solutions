// Spec: Multi-Head Latent Attention decode (hard)
// LeetGPU challenge 114: weight-absorbed MLA. q̃_h = q_nope·W_UK_h;
// s = (q̃·c + q_pe·k_pe)/√(d+rope); a = softmax(s); latent = Σ a·c; o = latent·W_UV_h.
// Layouts: q (H, d+rope); kv_cache (S, rank+rope); W_UK (H, d, rank);
// W_UV (H, rank, d); output (H, d). Row-major throughout.
// Reference: CPU double. Tolerance 1e-3 + 1e-3 rel for the small cases, sampled
// cells on the perf shape (fp32-class sequential reference where chains are long).
// Perf: H=128, S=4096, rank=512, d=128, rope=64.
// Signature: solve(q, kv_cache, W_UK, W_UV, output, H, S, rank, d, rope)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <tuple>

extern "C" void solve(const float* q, const float* kv_cache, const float* W_UK, const float* W_UV,
                      float* output, int num_heads, int seq_len, int kv_lora_rank, int head_dim,
                      int rope_dim);

// full double reference for one head
static void ref_head(const std::vector<float>& q, const std::vector<float>& kv,
                     const std::vector<float>& WUK, const std::vector<float>& WUV,
                     std::vector<float>& out, int h, int S, int rank, int d, int rope) {
    int dr = rank + rope;
    double scale = 1.0 / sqrt((double)(d + rope));
    const float* qrow = q.data() + (size_t)h * (d + rope);
    const float* wuk = WUK.data() + (size_t)h * d * rank;
    const float* wuv = WUV.data() + (size_t)h * rank * d;
    std::vector<double> qt(rank, 0.0);
    for (int r = 0; r < rank; r++) {
        double acc = 0;
        for (int c = 0; c < d; c++) acc += (double)qrow[c] * wuk[(size_t)c * rank + r];
        qt[r] = acc;
    }
    std::vector<double> s(S), a(S);
    double mx = -1e300;
    for (int t = 0; t < S; t++) {
        const float* crow = kv.data() + (size_t)t * dr;
        double acc = 0;
        for (int r = 0; r < rank; r++) acc += qt[r] * crow[r];
        for (int r = 0; r < rope; r++) acc += (double)qrow[d + r] * crow[rank + r];
        s[t] = acc * scale;
        if (s[t] > mx) mx = s[t];
    }
    double L = 0;
    for (int t = 0; t < S; t++) { a[t] = exp(s[t] - mx); L += a[t]; }
    std::vector<double> lat(rank, 0.0);
    for (int t = 0; t < S; t++) {
        const float* crow = kv.data() + (size_t)t * dr;
        for (int r = 0; r < rank; r++) lat[r] += a[t] / L * crow[r];
    }
    for (int c = 0; c < d; c++) {
        double acc = 0;
        for (int r = 0; r < rank; r++) acc += lat[r] * wuv[(size_t)r * d + c];
        out[(size_t)h * d + c] = (float)acc;
    }
}

static bool run_case(const std::vector<float>& q, const std::vector<float>& kv,
                     const std::vector<float>& WUK, const std::vector<float>& WUV,
                     int H, int S, int rank, int d, int rope, bool full,
                     const char* tag) {
    size_t qn = (size_t)H * (d + rope), kn = (size_t)S * (rank + rope);
    size_t ukn = (size_t)H * d * rank, uvn = (size_t)H * rank * d, on = (size_t)H * d;
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_kv = (int*)cuda_malloc_f(kn);
    int* d_uk = (int*)cuda_malloc_f(ukn);
    int* d_uv = (int*)cuda_malloc_f(uvn);
    int* d_o = (int*)cuda_malloc_f(on);
    std::vector<float> g(on, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), on * 4);
    cuda_memcpy_h2d(d_q, q.data(), qn * 4);
    cuda_memcpy_h2d(d_kv, kv.data(), kn * 4);
    cuda_memcpy_h2d(d_uk, WUK.data(), ukn * 4);
    cuda_memcpy_h2d(d_uv, WUV.data(), uvn * 4);
    solve((float*)d_q, (float*)d_kv, (float*)d_uk, (float*)d_uv, (float*)d_o,
          H, S, rank, d, rope);
    cuda_sync();
    std::vector<float> got(on);
    cuda_memcpy_d2h(got.data(), d_o, on * 4);
    std::vector<float> ref(on);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<int> heads;
    if (full) { for (int h = 0; h < H; h++) heads.push_back(h); }
    else { heads = {0, H / 2, H - 1}; }
    for (int h : heads) ref_head(q, kv, WUK, WUV, ref, h, S, rank, d, rope);
    for (int h : heads)
        for (int c = 0; c < d; c++) {
            size_t idx = (size_t)h * d + c;
            float df = fabsf(got[idx] - ref[idx]);
            if (df > 1e-3f + 1e-3f * fabsf(ref[idx])) {
                if (first == SIZE_MAX) first = idx;
                bad++; if (df > worst) worst = df;
            }
        }
    bool ok = bad == 0;
    printf("%-12s H=%d S=%d r=%d d=%d rope=%d (%zu heads): %s", tag, H, S, rank, d, rope,
           heads.size(), ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[h%zu,c%zu] got %g want %g worst %g)", bad, fi / d, fi % d,
               first == SIZE_MAX ? 0.f : got[fi],
               first == SIZE_MAX ? 0.f : ref[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(114);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto gen = [&](int H, int S, int rank, int d, int rope, bool zero_q, bool zero_kv) {
        std::vector<float> q((size_t)H * (d + rope)), kv((size_t)S * (rank + rope));
        std::vector<float> WUK((size_t)H * d * rank), WUV((size_t)H * rank * d);
        if (!zero_q) for (auto& x : q) x = nd(rng);
        if (!zero_kv) for (auto& x : kv) x = nd(rng);
        for (auto& x : WUK) x = 0.1f * nd(rng);
        for (auto& x : WUV) x = 0.1f * nd(rng);
        return std::make_tuple(q, kv, WUK, WUV);
    };
    // statement example (hand-checked [2.0, 3.0; 0.6405, 0.3595])
    {
        int H = 2, S = 2, rank = 2, d = 2, rope = 1;
        std::vector<float> q = {1,0,1,  0,1,0};
        std::vector<float> kv = {1,0,0,  0,1,1};
        std::vector<float> WUK = {1,0, 0,1,   0,1, 1,0};
        std::vector<float> WUV = {1,2, 3,4,   1,0, 0,1};
        int* d_q = (int*)cuda_malloc_f(6); int* d_kv = (int*)cuda_malloc_f(6);
        int* d_uk = (int*)cuda_malloc_f(8); int* d_uv = (int*)cuda_malloc_f(8);
        int* d_o = (int*)cuda_malloc_f(4);
        std::vector<float> g(4, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 16);
        cuda_memcpy_h2d(d_q, q.data(), 24); cuda_memcpy_h2d(d_kv, kv.data(), 24);
        cuda_memcpy_h2d(d_uk, WUK.data(), 32); cuda_memcpy_h2d(d_uv, WUV.data(), 32);
        solve((float*)d_q, (float*)d_kv, (float*)d_uk, (float*)d_uv, (float*)d_o,
              H, S, rank, d, rope);
        cuda_sync();
        std::vector<float> got(4);
        cuda_memcpy_d2h(got.data(), d_o, 16);
        float want[4] = {2.0f, 3.0f, 0.6405f, 0.3595f};
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 1e-3f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single position
    {
        auto [q, kv, WUK, WUV] = gen(1, 1, 2, 2, 1, false, false);
        if (!run_case(q, kv, WUK, WUV, 1, 1, 2, 2, 1, true, "single")) return 1;
    }
    // zero query → uniform attention
    {
        auto [q, kv, WUK, WUV] = gen(1, 3, 8, 4, 2, true, false);
        if (!run_case(q, kv, WUK, WUV, 1, 3, 8, 4, 2, true, "zero-q")) return 1;
    }
    // zero cache → zero output
    {
        auto [q, kv, WUK, WUV] = gen(4, 4, 8, 4, 4, false, true);
        if (!run_case(q, kv, WUK, WUV, 4, 4, 8, 4, 4, true, "zero-kv")) return 1;
    }
    // pow2 shapes
    {
        auto [q, kv, WUK, WUV] = gen(8, 64, 64, 32, 16, false, false);
        if (!run_case(q, kv, WUK, WUV, 8, 64, 64, 32, 16, true, "pow2a")) return 1;
    }
    {
        auto [q, kv, WUK, WUV] = gen(16, 256, 128, 64, 32, false, false);
        if (!run_case(q, kv, WUK, WUV, 16, 256, 128, 64, 32, false, "pow2b")) return 1;
    }
    // non-pow2
    {
        auto [q, kv, WUK, WUV] = gen(3, 30, 48, 24, 12, false, false);
        if (!run_case(q, kv, WUK, WUV, 3, 30, 48, 24, 12, true, "np1")) return 1;
    }
    {
        auto [q, kv, WUK, WUV] = gen(5, 100, 96, 40, 20, false, false);
        if (!run_case(q, kv, WUK, WUV, 5, 100, 96, 40, 20, true, "np2")) return 1;
    }
    {
        auto [q, kv, WUK, WUV] = gen(6, 255, 64, 32, 16, false, false);
        if (!run_case(q, kv, WUK, WUV, 6, 255, 64, 32, 16, false, "np3")) return 1;
    }
    // realistic 1K decode (rank 512)
    {
        auto [q, kv, WUK, WUV] = gen(32, 1024, 512, 128, 64, false, false);
        if (!run_case(q, kv, WUK, WUV, 32, 1024, 512, 128, 64, false, "1k")) return 1;
    }
    // perf shape H=128, S=4096, rank=512, d=128, rope=64 — sampled heads
    {
        auto [q, kv, WUK, WUV] = gen(128, 4096, 512, 128, 64, false, false);
        if (!run_case(q, kv, WUK, WUV, 128, 4096, 512, 128, 64, false, "perf-shape")) return 1;
    }
    printf("multi-head-latent-attention: all ok\n");
    return 0;
}
