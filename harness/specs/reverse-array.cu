// Spec: Reverse Array (easy)
// LeetGPU challenge 19: reverse float32 array in place.
// Signature: solve(float* input, int N)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(float* input, int N);

extern "C" int run_spec() {
    const int Ns[] = {1, 2, 3, 4, 15, 16, 255, 1000, 10001, 25000000};
    for (int N : Ns) {
        float* d = cuda_malloc_f(N);
        fill_random_f(d, N, -1000.0f, 1000.0f, (unsigned)N);

        std::vector<float> h;
        download_f(d, N, h);
        std::vector<float> ref(h.rbegin(), h.rend());

        solve(d, N);
        cuda_sync();

        std::string detail;
        if (!compare_f(d, ref.data(), N, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "reverse-array N=%d: %s\n", N, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
