// Spec: SiLU (easy)
// LeetGPU challenge 52: y = x * sigmoid(x) = x / (1 + exp(-x)).
// Signature: solve(const float* input, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <string>

extern "C" void solve(const float* input, float* output, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 4, 16, 255, 1024, 50000};
    for (int N : Ns) {
        float *in = cuda_malloc_f(N), *out = cuda_malloc_f(N);
        fill_random_f(in, N, -50.0f, 50.0f, (unsigned)N);

        solve(in, out, N);
        cuda_sync();

        std::vector<float> h, ref(N);
        download_f(in, N, h);
        for (int i = 0; i < N; i++) {
            double x = h[i];
            ref[i] = (float)(x / (1.0 + exp(-x)));
        }

        std::string detail;
        if (!compare_f(out, ref.data(), N, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "silu N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
