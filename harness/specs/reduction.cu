// Spec: Reduction (medium)
// LeetGPU challenge 4: output[0] = sum(input), float32, N up to ~15M.
// Reference computes in double then casts; we allow a modest tolerance.
// NOTE: solution uses atomicAdd into output, so the harness zero-fills it —
// matching the platform convention (out buffers are zero-initialized).
// Signature: solve(const float* input, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int N);

extern "C" int run_spec() {
    struct Case { int N; float lo, hi; };
    const Case cases[] = {
        {1, -10.0f, 10.0f}, {4, -10.0f, 10.0f}, {8, 0.0f, 10.0f}, {1024, 0.0f, 0.0f},
        {10000, 0.0f, 1000.0f}, {15000000, 0.0f, 1000.0f}, {4194304, 0.0f, 1000.0f},
    };
    for (const Case& c : cases) {
        float* in = cuda_malloc_f(c.N);
        float* out = cuda_malloc_f(1);
        fill_random_f(in, c.N, c.lo, c.hi, (unsigned)c.N);
        float zero = 0.0f;
        cuda_memcpy_h2d(out, &zero, sizeof(float));

        solve(in, out, c.N);
        cuda_sync();

        std::vector<float> h;
        download_f(in, c.N, h);
        // reference: sum in double
        double acc = 0.0;
        for (int i = 0; i < c.N; i++) acc += h[i];
        float ref = (float)acc;

        std::string detail;
        // large N of same-sign values: float sum has error ~ sqrt(N)*eps*sum
        float tol = 1e-4f + 1e-4f * fabsf(ref) * 0.01f;
        if (!compare_f(out, &ref, 1, tol, 1e-4f, detail)) {
            fprintf(stderr, "reduction N=%d: %s\n", c.N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
