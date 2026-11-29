// Spec: Block-sparse KV selection attention, decode step (hard)
// LeetGPU challenge 119: mean-pool K into block summaries, score with UNSCALED
// Q·mean(K), keep top min(sel, nb) blocks (ties → smaller index), then one
// softmax attention (scale 1/√d) over the selected positions.
// Reference: CPU double. Tolerance 1e-4 + 1e-4 rel (platform atol/rtol).
// Perf: H=32, S=8192, d=128, bs=64, sel=32.
// Signature: solve(Q, K, V, output, num_heads, seq_len, head_dim, block_size, num_selected)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <tuple>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int num_heads,
                      int seq_len, int head_dim, int block_size, int num_selected);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, int H, int S, int d, int bs, int sel,
                     bool full, const char* tag) {
    size_t qn = (size_t)H * d, kn = (size_t)H * S * d, on = (size_t)H * d;
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_k = (int*)cuda_malloc_f(kn);
    int* d_v = (int*)cuda_malloc_f(kn);
    int* d_o = (int*)cuda_malloc_f(on);
    std::vector<float> g(on, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), on * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_k, K.data(), kn * 4);
    cuda_memcpy_h2d(d_v, V.data(), kn * 4);
    solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, H, S, d, bs, sel);
    cuda_sync();
    // double reference
    int nb = (S + bs - 1) / bs;
    int kmax = std::min(sel, nb);
    double scale = 1.0 / sqrt((double)d);
    std::vector<float> got(on);
    cuda_memcpy_d2h(got.data(), d_o, on * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<int> heads;
    if (full) { for (int h = 0; h < H; h++) heads.push_back(h); }
    else { heads = {0, H / 2, H - 1}; }
    for (int h : heads) {
        // block scores (unscaled)
        std::vector<double> sc(nb);
        std::vector<int> order(nb);
        for (int b = 0; b < nb; b++) {
            int start = b * bs, cnt = std::min(bs, S - start);
            double acc = 0;
            std::vector<double> mk(d, 0.0);
            for (int t = 0; t < cnt; t++)
                for (int c = 0; c < d; c++)
                    mk[c] += K[((size_t)h * S + start + t) * d + c];
            for (int c = 0; c < d; c++) mk[c] /= cnt;
            double dot = 0;
            for (int c = 0; c < d; c++) dot += (double)Q[(size_t)h * d + c] * mk[c];
            sc[b] = dot;
            order[b] = b;
        }
        // deterministic stable sort: score desc, ties → smaller index
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b2) { return sc[a] > sc[b2]; });
        // softmax over selected positions (in selected-block order)
        std::vector<double> scores;
        std::vector<int> positions;
        for (int j = 0; j < kmax; j++) {
            int b = order[j];
            int start = b * bs, cnt = std::min(bs, S - start);
            for (int t = 0; t < cnt; t++) {
                int p = start + t;
                double dot = 0;
                for (int c = 0; c < d; c++)
                    dot += (double)Q[(size_t)h * d + c] * K[((size_t)h * S + p) * d + c];
                scores.push_back(dot * scale);
                positions.push_back(p);
            }
        }
        double mx = *std::max_element(scores.begin(), scores.end());
        std::vector<double> w(scores.size());
        double L = 0;
        for (size_t i = 0; i < scores.size(); i++) { w[i] = exp(scores[i] - mx); L += w[i]; }
        for (int c = 0; c < d; c++) {
            double acc = 0;
            for (size_t i = 0; i < positions.size(); i++)
                acc += w[i] * V[((size_t)h * S + positions[i]) * d + c];
            float want = (float)(acc / L);
            size_t idx = (size_t)h * d + c;
            float df = fabsf(got[idx] - want);
            if (df > 1e-4f + 1e-4f * fabsf(want)) {
                if (first == SIZE_MAX) first = idx;
                bad++; if (df > worst) worst = df;
            }
        }
    }
    bool ok = bad == 0;
    printf("%-12s H=%d S=%d d=%d bs=%d sel=%d (%zu heads): %s", tag, H, S, d, bs, sel,
           heads.size(), ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[h%zu,c%zu] got %g want %g worst %g)", bad, fi / d, fi % d,
               first == SIZE_MAX ? 0.f : got[fi],
               first == SIZE_MAX ? 0.f : 0.f, worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(119);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto gen = [&](int H, int S, int d, bool zero_q, bool zero_k) {
        std::vector<float> Q((size_t)H * d), K((size_t)H * S * d), V((size_t)H * S * d);
        if (!zero_q) for (auto& x : Q) x = nd(rng);
        if (!zero_k) for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = nd(rng);
        return std::make_tuple(Q, K, V);
    };
    // statement example (hand-checked [2,3; 6,7])
    {
        int H = 2, S = 4, d = 2, bs = 2, sel = 1;
        std::vector<float> Q = {1,0, 0,1};
        std::vector<float> K = {1,0, 1,0, 0,1, 0,1,  1,0, 1,0, 0,1, 0,1};
        std::vector<float> V = {1,2, 3,4, 5,6, 7,8,  1,2, 3,4, 5,6, 7,8};
        int* d_q = (int*)cuda_malloc_f(4); int* d_k = (int*)cuda_malloc_f(16);
        int* d_v = (int*)cuda_malloc_f(16); int* d_o = (int*)cuda_malloc_f(4);
        std::vector<float> g(4, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 16);
        cuda_memcpy_h2d(d_q, Q.data(), 16); cuda_memcpy_h2d(d_k, K.data(), 64);
        cuda_memcpy_h2d(d_v, V.data(), 64);
        solve((float*)d_q, (float*)d_k, (float*)d_v, (float*)d_o, H, S, d, bs, sel);
        cuda_sync();
        std::vector<float> got(4);
        cuda_memcpy_d2h(got.data(), d_o, 16);
        float want[4] = {2.0f, 3.0f, 6.0f, 7.0f};
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(got[i] - want[i]) > 1e-4f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single position, single block
    {
        auto [Q, K, V] = gen(1, 1, 8, false, false);
        if (!run_case(Q, K, V, 1, 1, 8, 1, 1, true, "1x1")) return 1;
    }
    // partial tail block
    {
        auto [Q, K, V] = gen(2, 3, 8, false, false);
        if (!run_case(Q, K, V, 2, 3, 8, 2, 1, true, "tail")) return 1;
    }
    // sel exceeds block count (dense)
    {
        auto [Q, K, V] = gen(2, 10, 8, false, false);
        if (!run_case(Q, K, V, 2, 10, 8, 4, 5, true, "dense")) return 1;
    }
    // zero query: all scores tie → smallest indices win
    {
        auto [Q, K, V] = gen(1, 16, 16, true, false);
        if (!run_case(Q, K, V, 1, 16, 16, 4, 2, true, "zero-q")) return 1;
    }
    // zero keys: uniform attention over first sel blocks
    {
        auto [Q, K, V] = gen(4, 64, 32, false, true);
        if (!run_case(Q, K, V, 4, 64, 32, 16, 2, true, "zero-k")) return 1;
    }
    // pow2 shapes
    {
        auto [Q, K, V] = gen(8, 128, 64, false, false);
        if (!run_case(Q, K, V, 8, 128, 64, 16, 4, true, "pow2")) return 1;
    }
    {
        auto [Q, K, V] = gen(4, 512, 128, false, false);
        if (!run_case(Q, K, V, 4, 512, 128, 32, 8, false, "pow2b")) return 1;
    }
    // non-pow2 with tails
    {
        auto [Q, K, V] = gen(2, 30, 64, false, false);
        if (!run_case(Q, K, V, 2, 30, 64, 8, 3, true, "np1")) return 1;
    }
    {
        auto [Q, K, V] = gen(6, 255, 100, false, false);
        if (!run_case(Q, K, V, 6, 255, 100, 25, 4, true, "np2")) return 1;
    }
    // realistic 1K decode
    {
        auto [Q, K, V] = gen(16, 1024, 128, false, false);
        if (!run_case(Q, K, V, 16, 1024, 128, 64, 8, false, "1k")) return 1;
    }
    // perf shape H=32, S=8192, d=128, bs=64, sel=32 — sampled heads
    {
        auto [Q, K, V] = gen(32, 8192, 128, false, false);
        if (!run_case(Q, K, V, 32, 8192, 128, 64, 32, false, "perf-shape")) return 1;
    }
    printf("block-sparse-kv-selection: all ok\n");
    return 0;
}
