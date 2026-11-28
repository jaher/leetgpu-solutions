// Spec: Stream Compaction (medium)
// LeetGPU challenge 72: keep A[i] > 0, order-preserving, into out (pre-
// zeroed; only out[:k] written by reference). Exact (atol=rtol=0).
// Perf: N=50M, A uniform [-1,1) → ~half selected.
// Signature: solve(const float* A, int N, float* out)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, int N, float* out);

extern "C" int run_spec() {
    struct Case { int N; unsigned seed; };
    const Case cases[] = {{1, 1}, {2, 2}, {5, 3}, {1000, 4}, {100000, 5}, {50000000, 6}};
    for (const Case& c : cases) {
        float* A = cuda_malloc_f(c.N);
        float* O = cuda_malloc_f(c.N);
        fill_random_f(A, c.N, -1.0f, 1.0f, c.seed);
        std::vector<float> zeros(c.N, 0.0f);
        upload_f(O, zeros);

        solve(A, c.N, O);
        cuda_sync();

        std::vector<float> h, href(c.N, 0.0f);
        download_f(A, c.N, h);
        size_t k = 0;
        for (int i = 0; i < c.N; i++)
            if (h[i] > 0.0f) href[k++] = h[i];

        std::string detail;
        bool ok = compare_f(O, href.data(), c.N, 0.0f, 0.0f, detail);
        if (!ok) fprintf(stderr, "stream-compaction N=%d: %s\n", c.N, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
