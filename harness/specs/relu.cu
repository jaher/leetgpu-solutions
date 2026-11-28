// Spec: ReLU (easy)
// LeetGPU challenge 21: output[i] = max(input[i], 0).
// Signature: solve(const float* input, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 2, 3, 5, 16, 255, 1024, 10000, 25000000};
    for (int N : Ns) {
        float *in = cuda_malloc_f(N), *out = cuda_malloc_f(N);
        fill_random_f(in, N, -100.0f, 100.0f, (unsigned)N);

        solve(in, out, N);
        cuda_sync();

        std::vector<float> h, ref(N);
        download_f(in, N, h);
        for (int i = 0; i < N; i++) ref[i] = h[i] > 0.0f ? h[i] : 0.0f;

        std::string detail;
        if (!compare_f(out, ref.data(), N, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "relu N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
