// Spec: Speculative tree attention (hard)
// LeetGPU challenge 132: node i attends to P context tokens + its
// ancestors-or-self in the draft tree (parents[i] < i, -1 = context child).
// Reference: CPU double over full (T·(P+depth)) per head. Tolerance
// 1e-4 + 1e-4 rel (platform atol/rtol).
// Perf: P=8192, T=64, H=32, D=128.
// Signature: solve(Q, K_cache, V_cache, K_tree, V_tree, parents, output, P, T, H, D)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <tuple>

extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const float* K_tree, const float* V_tree, const int* parents, float* output,
                      int P, int T, int H, int D);

static bool run_case(const std::vector<float>& Q, const std::vector<float>& Kc,
                     const std::vector<float>& Vc, const std::vector<float>& Kt,
                     const std::vector<float>& Vt, const std::vector<int>& par,
                     int P, int T, int H, int D, bool full, const char* tag) {
    size_t qn = (size_t)T * H * D, cn = (size_t)P * H * D, tn_ = (size_t)T * H * D;
    int* d_q = (int*)cuda_malloc_f(qn);
    int* d_kc = (int*)cuda_malloc_f(cn);
    int* d_vc = (int*)cuda_malloc_f(cn);
    int* d_kt = (int*)cuda_malloc_f(tn_);
    int* d_vt = (int*)cuda_malloc_f(tn_);
    int* d_par = cuda_malloc_i(par.size());
    int* d_o = (int*)cuda_malloc_f(qn);
    std::vector<float> g(qn, 777.0f);
    cuda_memcpy_h2d(d_o, g.data(), qn * 4);
    cuda_memcpy_h2d(d_q, Q.data(), qn * 4);
    cuda_memcpy_h2d(d_kc, Kc.data(), cn * 4);
    cuda_memcpy_h2d(d_vc, Vc.data(), cn * 4);
    cuda_memcpy_h2d(d_kt, Kt.data(), tn_ * 4);
    cuda_memcpy_h2d(d_vt, Vt.data(), tn_ * 4);
    cuda_memcpy_h2d(d_par, par.data(), par.size() * 4);
    solve((float*)d_q, (float*)d_kc, (float*)d_vc, (float*)d_kt, (float*)d_vt,
          (int*)d_par, (float*)d_o, P, T, H, D);
    cuda_sync();
    double scale = 1.0 / sqrt((double)D);
    // ancestor-or-self sets
    std::vector<std::vector<int>> anc(T);
    for (int i = 0; i < T; i++) {
        int p = i;
        while (p >= 0) { anc[i].push_back(p); p = par[p]; }
    }
    std::vector<float> got(qn);
    cuda_memcpy_d2h(got.data(), d_o, qn * 4);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<int> heads;
    if (full || H <= 4) { for (int h = 0; h < H; h++) heads.push_back(h); }
    else { heads = {0, H / 2, H - 1}; }
    std::vector<int> nodes;
    if (full || T <= 64) { for (int i = 0; i < T; i++) nodes.push_back(i); }
    else { for (int k = 0; k < 16; k++) nodes.push_back((int)((long long)k * T / 16)); }
    for (int h : heads) {
        for (int i : nodes) {
            std::vector<double> sc(P + anc[i].size());
            double mx = -1e300;
            for (int s = 0; s < P; s++) {
                double acc = 0;
                for (int c = 0; c < D; c++)
                    acc += (double)Q[((size_t)i * H + h) * D + c] * Kc[((size_t)s * H + h) * D + c];
                sc[s] = acc * scale;
                if (sc[s] > mx) mx = sc[s];
            }
            for (size_t a = 0; a < anc[i].size(); a++) {
                int jt = anc[i][a];
                double acc = 0;
                for (int c = 0; c < D; c++)
                    acc += (double)Q[((size_t)i * H + h) * D + c] * Kt[((size_t)jt * H + h) * D + c];
                sc[P + a] = acc * scale;
                if (sc[P + a] > mx) mx = sc[P + a];
            }
            double L = 0;
            for (size_t k = 0; k < sc.size(); k++) { sc[k] = exp(sc[k] - mx); L += sc[k]; }
            for (int c = 0; c < D; c++) {
                double acc = 0;
                for (int s = 0; s < P; s++)
                    acc += sc[s] * Vc[((size_t)s * H + h) * D + c];
                for (size_t a = 0; a < anc[i].size(); a++)
                    acc += sc[P + a] * Vt[((size_t)anc[i][a] * H + h) * D + c];
                float want = (float)(acc / L);
                size_t idx = ((size_t)i * H + h) * D + c;
                float df = fabsf(got[idx] - want);
                if (df > 1e-4f + 1e-4f * fabsf(want)) {
                    if (first == SIZE_MAX) first = idx;
                    bad++; if (df > worst) worst = df;
                }
            }
        }
    }
    bool ok = bad == 0;
    printf("%-12s P=%d T=%d H=%d D=%d (%zuh x %zun): %s", tag, P, T, H, D, heads.size(),
           nodes.size(), ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[n%zu,h%zu,c%zu] got %g worst %g)", bad, fi / (H * D),
               (fi / D) % H, fi % D, first == SIZE_MAX ? 0.f : got[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(132);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    auto gen = [&](int P, int T, int H, int D, const std::vector<int>& par, float sc) {
        std::vector<float> Q((size_t)T * H * D), Kc((size_t)P * H * D), Vc((size_t)P * H * D);
        std::vector<float> Kt((size_t)T * H * D), Vt((size_t)T * H * D);
        for (auto& x : Q) x = sc * ud(rng);
        for (auto& x : Kc) x = sc * ud(rng);
        for (auto& x : Vc) x = sc * ud(rng);
        for (auto& x : Kt) x = sc * ud(rng);
        for (auto& x : Vt) x = sc * ud(rng);
        return std::make_tuple(Q, Kc, Vc, Kt, Vt);
    };
    // platform generators
    auto chain = [](int T) { std::vector<int> p(T); for (int i = 0; i < T; i++) p[i] = i - 1; return p; };
    auto wide = [](int T, int br) {
        std::vector<int> p(T);
        for (int i = 0; i < T; i++) p[i] = (i == 0) ? -1 : (i - 1) / br;
        return p;
    };
    auto randtree = [](int T, unsigned seed) {
        std::mt19937 g(seed);
        std::vector<int> par = {-1};
        for (int i = 1; i < T; i++) par.push_back((int)(g() % (i + 1)) - 1);
        return par;
    };
    // statement example (hand-checked [1.6605,1.3395; 1.4011,1.5989; 2.0,1.1978])
    {
        int P = 1, T = 3, H = 1, D = 2;
        std::vector<int> par = {-1, 0, 0};
        std::vector<float> Q = {1,0, 0,1, 1,1};
        std::vector<float> Kc = {1,0}, Vc = {1,2};
        std::vector<float> Kt = {0,1, 1,1, 0,0}, Vt = {3,0, 0,3, 2,2};
        int* d_q = (int*)cuda_malloc_f(6); int* d_kc = (int*)cuda_malloc_f(2);
        int* d_vc = (int*)cuda_malloc_f(2); int* d_kt = (int*)cuda_malloc_f(6);
        int* d_vt = (int*)cuda_malloc_f(6); int* d_par = cuda_malloc_i(3);
        int* d_o = (int*)cuda_malloc_f(6);
        std::vector<float> g(6, 777.0f);
        cuda_memcpy_h2d(d_o, g.data(), 24);
        cuda_memcpy_h2d(d_q, Q.data(), 24); cuda_memcpy_h2d(d_kc, Kc.data(), 8);
        cuda_memcpy_h2d(d_vc, Vc.data(), 8); cuda_memcpy_h2d(d_kt, Kt.data(), 24);
        cuda_memcpy_h2d(d_vt, Vt.data(), 24); cuda_memcpy_h2d(d_par, par.data(), 12);
        solve((float*)d_q, (float*)d_kc, (float*)d_vc, (float*)d_kt, (float*)d_vt,
              (int*)d_par, (float*)d_o, P, T, H, D);
        cuda_sync();
        std::vector<float> got(6);
        cuda_memcpy_d2h(got.data(), d_o, 24);
        float want[6] = {1.6605f, 1.3395f, 1.4011f, 1.5989f, 2.0f, 1.1978f};
        bool ok = true;
        for (int i = 0; i < 6; i++)
            if (fabsf(got[i] - want[i]) > 1e-3f) {
                printf("example: [%d] got %g want %g\n", i, got[i], want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        if (!ok) return 1;
    }
    // single node, single context token
    {
        auto [Q, Kc, Vc, Kt, Vt] = gen(1, 1, 1, 1, {-1}, 1.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, {-1}, 1, 1, 1, 1, true, "min")) return 1;
    }
    // pure chain (reversed-mask trap)
    {
        auto par = chain(8);
        auto [Q, Kc, Vc, Kt, Vt] = gen(5, 8, 2, 4, par, 1.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 5, 8, 2, 4, true, "chain")) return 1;
    }
    // three roots + children
    {
        std::vector<int> par = {-1, -1, -1, 0, 1, 2};
        auto [Q, Kc, Vc, Kt, Vt] = gen(3, 6, 1, 8, par, 1.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 3, 6, 1, 8, true, "roots")) return 1;
    }
    // small random tree, negative-only V
    {
        auto par = randtree(7, 5);
        auto [Q, Kc, Vc, Kt, Vt] = gen(16, 7, 2, 16, par, 1.0f);
        for (auto& x : Vc) x = -fabsf(x);
        for (auto& x : Vt) x = -fabsf(x);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 16, 7, 2, 16, true, "neg-v")) return 1;
    }
    // big scores (±6 inputs, D=32 → scores ±6·6·√... large)
    {
        auto par = randtree(10, 6);
        auto [Q, Kc, Vc, Kt, Vt] = gen(33, 10, 2, 32, par, 6.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 33, 10, 2, 32, true, "big-scores")) return 1;
    }
    // wide tree (branching 2)
    {
        auto par = wide(15, 2);
        auto [Q, Kc, Vc, Kt, Vt] = gen(100, 15, 3, 24, par, 1.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 100, 15, 3, 24, true, "wide")) return 1;
    }
    // deep random tree, D=64
    {
        auto par = randtree(32, 8);
        auto [Q, Kc, Vc, Kt, Vt] = gen(256, 32, 4, 64, par, 1.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 256, 32, 4, 64, false, "deep")) return 1;
    }
    // D=256 bucket
    {
        auto par = randtree(16, 3);
        auto [Q, Kc, Vc, Kt, Vt] = gen(128, 16, 2, 256, par, 1.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 128, 16, 2, 256, false, "d256")) return 1;
    }
    // perf shape P=8192, T=64, H=32, D=128
    {
        auto par = randtree(64, 0);
        auto [Q, Kc, Vc, Kt, Vt] = gen(8192, 64, 32, 128, par, 1.0f);
        if (!run_case(Q, Kc, Vc, Kt, Vt, par, 8192, 64, 32, 128, false, "perf-shape")) return 1;
    }
    printf("speculative-tree-attention: all ok\n");
    return 0;
}
