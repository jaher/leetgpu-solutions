// Spec: 3D Convolution (medium)
// LeetGPU challenge 11: valid cross-correlation, stride 1, layout (depth, rows, cols).
// Perf: input 256x128x128, kernel 5x5x5. tol 1e-5.
// Signature: solve(const float* input, const float* kernel, float* output,
//                  int input_depth, int input_rows, int input_cols,
//                  int kernel_depth, int kernel_rows, int kernel_cols)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, const float* kernel, float* output, int input_depth,
                      int input_rows, int input_cols, int kernel_depth, int kernel_rows,
                      int kernel_cols);

static bool run_case(int id, int ir, int ic, int kd, int kr, int kc, unsigned seed) {
    size_t ni = (size_t)id * ir * ic, nk = (size_t)kd * kr * kc;
    int od = id - kd + 1, orows = ir - kr + 1, ocols = ic - kc + 1;
    size_t no = (size_t)od * orows * ocols;
    float* in = cuda_malloc_f(ni);
    float* k = cuda_malloc_f(nk);
    float* out = cuda_malloc_f(no);
    fill_random_f(in, ni, -1.0f, 1.0f, seed);
    fill_random_f(k, nk, -1.0f, 1.0f, seed + 1);

    solve(in, k, out, id, ir, ic, kd, kr, kc);
    cuda_sync();

    std::vector<float> hi, hk, href(no, 0.0f);
    download_f(in, ni, hi);
    download_f(k, nk, hk);
    for (int z = 0; z < od; z++)
        for (int y = 0; y < orows; y++)
            for (int x = 0; x < ocols; x++) {
                double acc = 0.0;
                for (int dz = 0; dz < kd; dz++)
                    for (int dy = 0; dy < kr; dy++)
                        for (int dx = 0; dx < kc; dx++) {
                            size_t ii = (((size_t)(z + dz) * ir + (y + dy)) * ic) + (x + dx);
                            size_t kk = (((size_t)dz * kr + dy) * kc) + dx;
                            acc += (double)hi[ii] * (double)hk[kk];
                        }
                href[(((size_t)z * orows + y) * ocols) + x] = (float)acc;
            }

    std::string detail;
    bool ok = compare_f(out, href.data(), no, 1e-4f, 1e-4f, detail);
    if (!ok) fprintf(stderr, "3d-convolution in=%dx%dx%d k=%dx%dx%d: %s\n", id, ir, ic, kd, kr, kc,
                     detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(4, 4, 4, 1, 1, 1, 1)) return 1;
    if (!run_case(4, 4, 4, 4, 4, 4, 2)) return 1;
    if (!run_case(6, 5, 7, 2, 3, 2, 3)) return 1;
    if (!run_case(32, 32, 32, 3, 3, 3, 4)) return 1;
    if (!run_case(64, 48, 40, 5, 5, 5, 5)) return 1;
    if (!run_case(256, 128, 128, 5, 5, 5, 6)) return 1;  // perf shape
    return 0;
}
