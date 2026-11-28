// Spec: GEGLU (easy)
// LeetGPU challenge 65: output[i] = input[i] * gelu(input[i + N/2]),
// gelu(x) = 0.5*x*(1+erf(x/sqrt(2))), exact (non-approximate) GELU.
// Signature: solve(const float* input, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* input, float* output, int N);

extern "C" int run_spec() {
    const int Ns[] = {2, 4, 16, 1000, 1000000};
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
            double gelu = 0.5 * x2 * (1.0 + erf(x2 / sqrt(2.0)));
            ref[i] = (float)(x1 * gelu);
        }

        std::string detail;
        // erf on GPU vs CPU libm: allow slightly looser tol; upstream atol=1e-5
        if (!compare_f(out, ref.data(), half, 1e-4f, 1e-4f, detail)) {
            fprintf(stderr, "geglu N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
