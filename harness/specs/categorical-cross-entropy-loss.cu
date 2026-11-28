// Spec: Categorical Cross Entropy Loss (medium)
// LeetGPU challenge 25: mean over rows of (logsumexp(row) - logit[label]).
// fp32, logits (N,C) row-major, labels int32. tol 1e-5.
// Perf: N=10000, C=1000, logits [-10,10).
// Signature: solve(const float* logits, const int* true_labels, float* loss,
//                  int N, int C)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>

extern "C" void solve(const float* logits, const int* true_labels, float* loss, int N, int C);

static bool run_case(int N, int C, unsigned seed, float lo = -10.0f, float hi = 10.0f) {
    size_t nl = (size_t)N * C;
    float* L = cuda_malloc_f(nl);
    int* Y = (int*)cuda_malloc_i(N);
    float* R = cuda_malloc_f(1);
    fill_random_f(L, nl, lo, hi, seed);

    std::mt19937 rng(seed + 777);
    std::uniform_int_distribution<int> d(0, C - 1);
    std::vector<int> h(N);
    for (auto& v : h) v = d(rng);
    cuda_memcpy_h2d(Y, h.data(), N * sizeof(int));
    float zero = 0.0f;
    cuda_memcpy_h2d(R, &zero, 4);

    solve(L, Y, R, N, C);
    cuda_sync();

    std::vector<float> hl;
    download_f(L, nl, hl);
    double total = 0.0;
    for (int i = 0; i < N; i++) {
        const float* row = hl.data() + (size_t)i * C;
        float mx = row[0];
        for (int c = 1; c < C; c++) mx = fmaxf(mx, row[c]);
        double s = 0.0;
        for (int c = 0; c < C; c++) s += exp((double)row[c] - mx);
        double lse = mx + log(s);
        total += lse - row[h[i]];
    }
    float ref = (float)(total / N);

    std::string detail;
    float tol = 1e-4f + 1e-5f * fabsf(ref);
    bool ok = compare_f(R, &ref, 1, tol, 1e-5f, detail);
    if (!ok) fprintf(stderr, "cce %dx%d: %s\n", N, C, detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 1, 1)) return 1;          // single logit: loss = 0
    if (!run_case(1, 4, 2)) return 1;
    if (!run_case(4, 8, 3)) return 1;
    if (!run_case(100, 50, 4)) return 1;
    if (!run_case(10000, 1000, 5)) return 1;   // perf shape
    return 0;
}
