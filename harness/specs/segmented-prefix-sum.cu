// Spec: Segmented Exclusive Prefix Sum (medium)
// LeetGPU challenge 70: out[i] = exclusive prefix sum within i's segment
// (flags[i]=1 starts a segment). tol 0.001. Perf: N=50M, segments of 256.
// Signature: solve(const float* values, const int* flags, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* values, const int* flags, float* output, int N);

extern "C" int run_spec() {
    struct Case { int N; int seg_len; unsigned seed; };
    const Case cases[] = {
        {1, 1, 1}, {4, 2, 2}, {16, 4, 3}, {1000, 7, 4}, {1000, 256, 5},
        {50000000, 256, 6},  // perf shape
    };
    for (const Case& c : cases) {
        int N = c.N;
        std::vector<float> hv(N);
        std::vector<int> hf(N, 0);
        // deterministic fill matching the perf generator's structure
        unsigned s = c.seed;
        for (int i = 0; i < N; i++) {
            s = s * 1664525u + 1013904223u;
            hv[i] = -1.0f + 2.0f * (float)((s >> 8) & 0xFFFF) / 65536.0f;
            if (i % c.seg_len == 0) hf[i] = 1;
        }
        hf[0] = 1;

        float* dV = cuda_malloc_f(N);
        int* dF = (int*)cuda_malloc_i(N);
        float* dO = cuda_malloc_f(N);
        upload_f(dV, hv);
        upload_i(dF, hf);

        solve(dV, dF, dO, N);
        cuda_sync();

        // CPU reference: per-segment exclusive sums
        std::vector<float> href(N, 0.0f);
        double run = 0.0;
        for (int i = 0; i < N; i++) {
            if (hf[i]) run = 0.0;
            href[i] = (float)run;
            run += hv[i];
        }

        std::string detail;
        bool ok = compare_f(dO, href.data(), N, 0.001f, 0.001f, detail);
        if (!ok) fprintf(stderr, "segmented-prefix N=%d seg=%d: %s\n", N, c.seg_len, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
