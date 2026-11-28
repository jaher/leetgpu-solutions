// Spec: 1D Convolution (easy)
// LeetGPU challenge 9: cross-correlation, output[i] = sum_j input[i+j]*kernel[j].
// output_size = input_size - kernel_size + 1.
// Signature: solve(const float* input, const float* kernel, float* output,
//                  int input_size, int kernel_size)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, const float* kernel, float* output, int input_size,
                      int kernel_size);

extern "C" int run_spec() {
    struct Case { int in_size, k_size; };
    const Case cases[] = {
        {4, 1}, {4, 4}, {5, 3}, {16, 5}, {100, 7}, {1000, 32},
        {1000, 999}, {10000, 64},
        {1500000, 2047},  // perf size
    };

    for (const Case& c : cases) {
        int out_size = c.in_size - c.k_size + 1;
        float* in = cuda_malloc_f(c.in_size);
        float* k = cuda_malloc_f(c.k_size);
        float* out = cuda_malloc_f(out_size);
        fill_random_f(in, c.in_size, -1.0f, 1.0f, (unsigned)(c.in_size + c.k_size));
        fill_random_f(k, c.k_size, -1.0f, 1.0f, (unsigned)(c.in_size * 2 + c.k_size));

        solve(in, k, out, c.in_size, c.k_size);
        cuda_sync();

        std::vector<float> hin, hk, href(out_size, 0.0f);
        download_f(in, c.in_size, hin);
        download_f(k, c.k_size, hk);
        for (int i = 0; i < out_size; i++) {
            double acc = 0.0;
            for (int j = 0; j < c.k_size; j++) acc += (double)hin[i + j] * (double)hk[j];
            href[i] = (float)acc;
        }

        std::string detail;
        if (!compare_f(out, href.data(), out_size, 1e-4f, 1e-4f, detail)) {
            fprintf(stderr, "1d-convolution in=%d k=%d: %s\n", c.in_size, c.k_size, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
