// Spec: 2D Jacobi Stencil (medium)
// LeetGPU challenge 69: one 5-point stencil iteration on the interior;
// boundary copied. tol 1e-5. Perf: 8192x8192.
// Signature: solve(const float* input, float* output, int rows, int cols)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int rows, int cols);

extern "C" int run_spec() {
    struct Case { int rows, cols; };
    const Case cases[] = {{1, 1}, {2, 2}, {3, 3}, {5, 7}, {16, 16}, {64, 48}, {257, 129},
                          {8192, 8192}};
    for (const Case& c : cases) {
        size_t n = (size_t)c.rows * c.cols;
        float* in = cuda_malloc_f(n);
        float* out = cuda_malloc_f(n);
        fill_random_f(in, n, -1.0f, 1.0f, (unsigned)(c.rows * 7 + c.cols));

        solve(in, out, c.rows, c.cols);
        cuda_sync();

        std::vector<float> hi, href(n);
        download_f(in, n, hi);
        for (int r = 0; r < c.rows; r++)
            for (int col = 0; col < c.cols; col++) {
                size_t idx = (size_t)r * c.cols + col;
                if (r == 0 || r == c.rows - 1 || col == 0 || col == c.cols - 1) {
                    href[idx] = hi[idx];
                } else {
                    href[idx] = 0.25f * (hi[idx - c.cols] + hi[idx + c.cols] + hi[idx - 1] +
                                         hi[idx + 1]);
                }
            }

        std::string detail;
        if (!compare_f(out, href.data(), n, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "jacobi %dx%d: %s\n", c.rows, c.cols, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
