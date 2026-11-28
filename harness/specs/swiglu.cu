// Spec: SwiGLU (easy)
// LeetGPU challenge 54: output[i] = silu(input[i]) * input[i + N/2], N even.
// Signature: solve(const float* input, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* input, float* output, int N);

extern "C" int run_spec() {
    const int Ns[] = {2, 4, 16, 100, 1000, 100000};
    for (int N : Ns) {
        int half = N / 2;
        float *in = cuda_malloc_f(N), *out = cuda_malloc_f(half);
        fill_random_f(in, N, -100.0f, 100.0f, (unsigned)N);

        solve(in, out, N);
        cuda_sync();

        std::vector<float> h, ref(half);
        download_f(in, N, h);
        for (int i = 0; i < half; i++) {
            double x1 = h[i], x2 = h[i + half];
            ref[i] = x1 / (1.0 + exp(-x1)) * x2;
        }

        std::string detail;
        if (!compare_f(out, ref.data(), half, 1e-4f, 1e-5f, detail)) {
            fprintf(stderr, "swiglu N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
