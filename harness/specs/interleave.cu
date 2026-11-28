// Spec: Interleave Arrays (easy)
// LeetGPU challenge 63: output[2i]=A[i], output[2i+1]=B[i].
// Signature: solve(const float* A, const float* B, float* output, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* A, const float* B, float* output, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 2, 3, 16, 255, 1000, 25000000};
    for (int N : Ns) {
        float *A = cuda_malloc_f(N), *B = cuda_malloc_f(N), *out = cuda_malloc_f(2 * (size_t)N);
        fill_random_f(A, N, -10.0f, 10.0f, (unsigned)N);
        fill_random_f(B, N, -10.0f, 10.0f, (unsigned)N + 7);

        solve(A, B, out, N);
        cuda_sync();

        std::vector<float> ha, hb, ref(2 * (size_t)N);
        download_f(A, N, ha);
        download_f(B, N, hb);
        for (int i = 0; i < N; i++) {
            ref[2 * (size_t)i] = ha[i];
            ref[2 * (size_t)i + 1] = hb[i];
        }

        std::string detail;
        if (!compare_f(out, ref.data(), 2 * (size_t)N, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "interleave N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
