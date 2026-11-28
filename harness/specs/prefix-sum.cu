// Spec: Prefix Sum (medium)
// LeetGPU challenge 16: inclusive prefix sum (cumsum), fp32. tol 0.01/0.01.
// Perf: N=250k, values [-100, 100).
// Signature: solve(const float* input, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 2, 3, 5, 255, 256, 257, 1000, 511, 4096, 250000};
    for (int N : Ns) {
        float* in = cuda_malloc_f(N);
        float* out = cuda_malloc_f(N);
        fill_random_f(in, N, -100.0f, 100.0f, (unsigned)N);

        solve(in, out, N);
        cuda_sync();

        std::vector<float> h, ref(N);
        download_f(in, N, h);
        double acc = 0.0;
        for (int i = 0; i < N; i++) {
            acc += h[i];
            ref[i] = (float)acc;
        }

        std::string detail;
        // fp32 running sums over 250k terms accumulate error; the challenge
        // tolerance is 1e-2 (loose for exactly this reason)
        float tol = 0.01f + 0.01f * 1.0f;
        if (!compare_f(out, ref.data(), N, tol, 0.01f, detail)) {
            fprintf(stderr, "prefix-sum N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
