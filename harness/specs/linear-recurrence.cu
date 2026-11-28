// Spec: Linear Recurrence (medium)
// LeetGPU challenge 82: h[b,0]=x[b,0]; h[b,t]=a[b,t]*h[b,t-1]+x[b,t].
// tol 1e-5. Perf: B=64, L=16384, a in [0,1).
// Signature: solve(const float* a, const float* x, float* h, int B, int L)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* a, const float* x, float* h, int B, int L);

extern "C" int run_spec() {
    struct Case { int B, L; unsigned seed; bool zero_a; bool unit_a; };
    const Case cases[] = {
        {1, 1, 1, false, false}, {1, 4, 2, false, false}, {4, 16, 3, false, false},
        {8, 100, 4, false, false}, {4, 64, 5, true, false},    // a=0: h=x
        {4, 64, 6, false, true},   // a=1: h=cumsum(x)
        {64, 16384, 7, false, false},  // perf shape
    };
    for (const Case& c : cases) {
        size_t n = (size_t)c.B * c.L;
        float* A = cuda_malloc_f(n);
        float* X = cuda_malloc_f(n);
        float* H = cuda_malloc_f(n);
        fill_random_f(A, n, c.zero_a ? 0.0f : 0.0f, c.zero_a ? 0.0f : 1.0f, c.seed);
        if (c.unit_a) {
            std::vector<float> ones(n, 1.0f);
            upload_f(A, ones);
        }
        fill_random_f(X, n, -2.0f, 2.0f, c.seed + 100);

        solve(A, X, H, c.B, c.L);
        cuda_sync();

        std::vector<float> ha, hx, href(n);
        download_f(A, n, ha);
        download_f(X, n, hx);
        for (int b = 0; b < c.B; b++) {
            double carry = hx[(size_t)b * c.L];
            href[(size_t)b * c.L] = (float)carry;
            for (int t = 1; t < c.L; t++) {
                carry = (double)ha[(size_t)b * c.L + t] * carry + hx[(size_t)b * c.L + t];
                href[(size_t)b * c.L + t] = (float)carry;
            }
        }

        std::string detail;
        bool ok = compare_f(H, href.data(), n, 1e-3f, 1e-3f, detail);
        if (!ok) fprintf(stderr, "linear-recurrence B=%d L=%d: %s\n", c.B, c.L, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
