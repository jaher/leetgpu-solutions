// Spec: MoE Top-K Gating (medium)
// LeetGPU challenge 67: per row of (M,E) logits: top-k (desc, stable),
// softmax over the k values, write weights (M,k) and indices (M,k) int32.
// tol 1e-5 (weights), indices exact. Perf: M=1024, E=64, k=2.
// Signature: solve(const float* logits, float* topk_weights, int* topk_indices,
//                  int M, int E, int k)
#include "../spec.h"
#include <cstdio>
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E,
                      int k);

static bool run_case(int M, int E, int k, unsigned seed) {
    size_t nl = (size_t)M * E;
    float* L = cuda_malloc_f(nl);
    float* W = cuda_malloc_f((size_t)M * k);
    int* I = (int*)cuda_malloc_i((size_t)M * k);
    fill_random_f(L, nl, -5.0f, 5.0f, seed);

    solve(L, W, I, M, E, k);
    cuda_sync();

    std::vector<float> hl;
    download_f(L, nl, hl);
    std::vector<float> href_w((size_t)M * k);
    std::vector<int> href_i((size_t)M * k);
    for (int m = 0; m < M; m++) {
        const float* row = hl.data() + (size_t)m * E;
        // top-k descending, ties by lower index first
        std::vector<int> order(E);
        for (int i = 0; i < E; i++) order[i] = i;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return row[a] > row[b]; });
        float mx = row[order[0]];
        float s = 0.0f;
        for (int i = 0; i < k; i++) s += expf(row[order[i]] - mx);
        for (int i = 0; i < k; i++) {
            href_w[(size_t)m * k + i] = expf(row[order[i]] - mx) / s;
            href_i[(size_t)m * k + i] = order[i];
        }
    }

    std::string detail;
    bool ok = compare_f(W, href_w.data(), (size_t)M * k, 1e-4f, 1e-4f, detail);
    if (ok) ok = compare_i(I, href_i.data(), (size_t)M * k, detail);
    if (!ok) fprintf(stderr, "moe-gating M=%d E=%d k=%d: %s\n", M, E, k, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 3, 1, 1)) return 1;
    if (!run_case(2, 4, 2, 2)) return 1;
    if (!run_case(3, 8, 3, 3)) return 1;
    if (!run_case(4, 16, 4, 4)) return 1;
    if (!run_case(64, 64, 2, 5)) return 1;
    if (!run_case(1024, 64, 2, 6)) return 1;  // perf shape
    return 0;
}
