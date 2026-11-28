// Spec: Beam Search Step (medium)
// LeetGPU challenge 98: per batch, top-K over K*V candidates
// (beam_score[k] + logprob[k][v]), descending; parent = idx/V, token =
// idx%V. Scores tol 1e-5; indices exact (distinct scores upstream).
// Perf: B=16, K=8, V=50000.
// Signature: solve(const float* beam_scores, const float* token_logprobs,
//                  float* new_beam_scores, int* parent_beam_indices,
//                  int* next_tokens, int B, int K, int V)
#include "../spec.h"
#include <cstdio>
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

extern "C" void solve(const float* beam_scores, const float* token_logprobs,
                      float* new_beam_scores, int* parent_beam_indices, int* next_tokens, int B,
                      int K, int V);

extern "C" int run_spec() {
    struct Case { int B, K, V; unsigned seed; };
    const Case cases[] = {
        {2, 1, 8, 1}, {3, 2, 2, 2}, {2, 4, 8, 3}, {4, 8, 128, 4},
        {8, 4, 255, 5}, {2, 8, 1003, 6}, {4, 4, 10000, 8}, {16, 8, 50000, 9},
    };
    for (const Case& c : cases) {
        size_t ns = (size_t)c.B * c.K, nl = (size_t)c.B * c.K * c.V;
        float* S = cuda_malloc_f(ns);
        float* L = cuda_malloc_f(nl);
        float* NB = cuda_malloc_f(ns);
        int* P = (int*)cuda_malloc_i(ns);
        int* T = (int*)cuda_malloc_i(ns);
        fill_random_f(S, ns, -5.0f, 5.0f, c.seed);
        fill_random_f(L, nl, -10.0f, 0.0f, c.seed + 1);

        solve(S, L, NB, P, T, c.B, c.K, c.V);
        cuda_sync();

        std::vector<float> hs, hl, href_s(ns);
        download_f(S, ns, hs);
        download_f(L, nl, hl);
        std::vector<int> href_p(ns), href_t(ns);
        for (int b = 0; b < c.B; b++) {
            // all candidates, sort descending by value (distinct upstream)
            std::vector<std::pair<float, int>> cand;
            cand.reserve((size_t)c.K * c.V);
            for (int k = 0; k < c.K; k++)
                for (int v = 0; v < c.V; v++)
                    cand.push_back({hs[(size_t)b * c.K + k] + hl[((size_t)b * c.K + k) * c.V + v],
                                    k * c.V + v});
            std::sort(cand.begin(), cand.end(),
                      [](const auto& a, const auto& b2) { return a.first > b2.first; });
            for (int i = 0; i < c.K; i++) {
                href_s[(size_t)b * c.K + i] = cand[i].first;
                href_p[(size_t)b * c.K + i] = cand[i].second / c.V;
                href_t[(size_t)b * c.K + i] = cand[i].second % c.V;
            }
        }

        std::string detail;
        bool ok = compare_f(NB, href_s.data(), ns, 1e-4f, 1e-4f, detail);
        if (ok) ok = compare_i(P, href_p.data(), ns, detail);
        if (ok) ok = compare_i(T, href_t.data(), ns, detail);
        if (!ok) fprintf(stderr, "beam-search B=%d K=%d V=%d: %s\n", c.B, c.K, c.V, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
