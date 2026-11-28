// Spec: FP16 Dot Product (medium)
// LeetGPU challenge 58: fp32 accumulate, fp16 output. tol 0.05.
// Perf: N=100M fp16.
// Signature: solve(const half* A, const half* B, half* result, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const unsigned short* A, const unsigned short* B, unsigned short* result,
                      int N);

extern "C" int run_spec() {
    struct Case { int N; };
    const Case cases[] = {{1}, {2}, {3}, {16}, {1000}, {100000}, {100000000}};
    for (const Case& c : cases) {
        unsigned short* A = cuda_malloc_h(c.N);
        unsigned short* B = cuda_malloc_h(c.N);
        unsigned short* R = cuda_malloc_h(1);
        fill_random_h(A, c.N, -1.0f, 1.0f, (unsigned)c.N);
        fill_random_h(B, c.N, -1.0f, 1.0f, (unsigned)c.N + 9);
        float zero = 0.0f;
        upload_h(R, std::vector<float>{zero});

        solve(A, B, R, c.N);
        cuda_sync();

        std::vector<float> ha, hb;
        download_h(A, c.N, ha);
        download_h(B, c.N, hb);
        double acc = 0.0;
        for (int i = 0; i < c.N; i++) acc += (double)ha[i] * hb[i];
        float ref = (float)acc;

        std::string detail;
        // fp16 output quantizes to ~1e-3 relative; tol 0.05 covers it
        bool ok = compare_h(R, &ref, 1, 0.05f, 0.05f, detail);
        if (!ok) fprintf(stderr, "fp16-dot N=%d: %s\n", c.N, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
