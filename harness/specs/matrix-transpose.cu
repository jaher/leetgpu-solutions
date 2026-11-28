// Spec: Matrix Transpose (easy)
// LeetGPU challenge 3: output(c,r) = input(r,c)^T; input rows x cols, output cols x rows.
// Signature: solve(const float* input, float* output, int rows, int cols)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int rows, int cols);

extern "C" int run_spec() {
    struct Case { int rows, cols; };
    const Case cases[] = {
        {1, 1}, {2, 3}, {3, 1}, {2, 2}, {1, 4}, {4, 1},
        {4, 6}, {8, 8}, {16, 12}, {32, 8}, {8, 32},
        {17, 33}, {65, 129}, {511, 257},
        {7000, 6000},  // perf size
    };

    for (const Case& c : cases) {
        size_t n = (size_t)c.rows * c.cols;
        float* in = cuda_malloc_f(n);
        float* out = cuda_malloc_f(n);
        fill_random_f(in, n, -10.0f, 10.0f, (unsigned)(c.rows * 31 + c.cols));

        solve(in, out, c.rows, c.cols);
        cuda_sync();

        std::vector<float> hin, hout(n);
        download_f(in, n, hin);
        for (int r = 0; r < c.rows; r++)
            for (int col = 0; col < c.cols; col++)
                hout[(size_t)col * c.rows + r] = hin[(size_t)r * c.cols + col];

        std::string detail;
        if (!compare_f(out, hout.data(), n, 1e-5f, 1e-5f, detail)) {
            fprintf(stderr, "matrix-transpose %dx%d: %s\n", c.rows, c.cols, detail.c_str());
            return 1;
        }
        cuda_free_all();
    }
    return 0;
}
