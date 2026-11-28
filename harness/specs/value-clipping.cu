// Spec: Value Clipping (easy)
// LeetGPU challenge 62: output[i] = clamp(input[i], lo, hi).
// Signature: solve(const float* input, float* output, float lo, float hi, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, float lo, float hi, int N);

extern "C" int run_spec() {
    struct Case { int N; float lo, hi; };
    const Case cases[] = {
        {1, -51.24f, 39.51f}, {4, -51.24f, 39.51f}, {16, -2.0f, 2.0f},
        {255, 0.0f, 100.0f}, {100000, -51.24f, 39.51f}, {1000, 5.0f, 5.0f},
    };
    for (const Case& c : cases) {
        float *in = cuda_malloc_f(c.N), *out = cuda_malloc_f(c.N);
        fill_random_f(in, c.N, -100.0f, 100.0f, (unsigned)c.N);

        solve(in, out, c.lo, c.hi, c.N);
        cuda_sync();

        std::vector<float> h, ref(c.N);
        download_f(in, c.N, h);
        for (int i = 0; i < c.N; i++) {
            float v = h[i] < c.lo ? c.lo : h[i];
            ref[i] = v > c.hi ? c.hi : v;
        }

        std::string detail;
        if (!compare_f(out, ref.data(), c.N, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "value-clipping N=%d: %s\n", c.N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
