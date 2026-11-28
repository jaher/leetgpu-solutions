// Spec: MoE Token Dispatch (medium)
// LeetGPU challenge 91: scatter tokens to per-expert buffers, stable order
// within each expert; token_counts per expert. tol 1e-5 (counts exact).
// Perf: T=16384, D=512, E=8, capacity=T.
// Signature: solve(const float* x, const int* expert_idx, float* dispatched_x,
//                  int* token_counts, int T, int D, int E, int capacity)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* x, const int* expert_idx, float* dispatched_x,
                      int* token_counts, int T, int D, int E, int capacity);

extern "C" int run_spec() {
    struct Case { int T, D, E, cap; unsigned seed; };
    const Case cases[] = {
        {4, 2, 2, 4, 1}, {8, 4, 3, 8, 2}, {100, 8, 4, 100, 3},
        {16384, 512, 8, 16384, 4},  // perf shape
    };
    for (const Case& c : cases) {
        size_t nx = (size_t)c.T * c.D;
        size_t nd = (size_t)c.E * c.cap * c.D;
        float* X = cuda_malloc_f(nx);
        int* EI = (int*)cuda_malloc_i(c.T);
        float* DX = cuda_malloc_f(nd);
        int* TC = (int*)cuda_malloc_i(c.E);
        fill_random_f(X, nx, -2.0f, 2.0f, c.seed);
        {
            std::mt19937 rng(c.seed + 50);
            std::uniform_int_distribution<int> d(0, c.E - 1);
            std::vector<int> h(c.T);
            for (auto& v : h) v = d(rng);
            upload_i(EI, h);
        }

        solve(X, EI, DX, TC, c.T, c.D, c.E, c.cap);
        cuda_sync();

        std::vector<float> hx;
        download_f(X, nx, hx);
        std::vector<int> hei(c.T);
        {
            std::mt19937 rng(c.seed + 50);
            std::uniform_int_distribution<int> d(0, c.E - 1);
            for (auto& v : hei) v = d(rng);
        }
        // reference
        std::vector<int> href_tc(c.E, 0);
        std::vector<float> href_dx(nd, 0.0f);
        for (int e = 0; e < c.E; e++) {
            int slot = 0;
            for (int t = 0; t < c.T; t++) {
                if (hei[t] == e) {
                    for (int d = 0; d < c.D; d++)
                        href_dx[((size_t)e * c.cap + slot) * c.D + d] = hx[(size_t)t * c.D + d];
                    slot++;
                }
            }
            href_tc[e] = slot;
        }
        std::vector<float> got_dx(nd);
        download_f(DX, nd, got_dx);
        std::vector<int> got_tc(c.E);
        cuda_memcpy_d2h(got_tc.data(), TC, c.E * sizeof(int));

        bool ok = true;
        std::string detail;
        if (!compare_f(DX, href_dx.data(), nd, 1e-5f, 1e-5f, detail)) ok = false;
        for (int e = 0; e < c.E && ok; e++) {
            if (got_tc[e] != href_tc[e]) {
                char buf[256];
                snprintf(buf, sizeof(buf), "count[%d]: got %d want %d", e, got_tc[e], href_tc[e]);
                detail = buf;
                ok = false;
            }
        }
        if (!ok) fprintf(stderr, "moe-dispatch T=%d E=%d: %s\n", c.T, c.E, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
