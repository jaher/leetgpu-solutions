// Spec: 2D Max Pooling (medium)
// LeetGPU challenge 42: NCHW max_pool2d with kernel_size/stride/padding.
// tol 1e-5 (max of floats = exact). Perf: N=4, C=64, H=W=256, k=3, s=2, p=1.
// Signature: solve(const float* input, float* output, int N, int C, int H,
//                  int W, int kernel_size, int stride, int padding)
#include "../spec.h"
#include <cstdio>
#include <string>

extern "C" void solve(const float* input, float* output, int N, int C, int H, int W,
                      int kernel_size, int stride, int padding);

static bool run_case(int N, int C, int H, int W, int k, int s, int p, unsigned seed) {
    size_t ni = (size_t)N * C * H * W;
    int H_out = (H + 2 * p - k) / s + 1;
    int W_out = (W + 2 * p - k) / s + 1;
    size_t no = (size_t)N * C * H_out * W_out;
    float* in = cuda_malloc_f(ni);
    float* out = cuda_malloc_f(no);
    fill_random_f(in, ni, -10.0f, 10.0f, seed);

    solve(in, out, N, C, H, W, k, s, p);
    cuda_sync();

    std::vector<float> hi, href(no);
    download_f(in, ni, hi);
    for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
            for (int ho = 0; ho < H_out; ho++)
                for (int wo = 0; wo < W_out; wo++) {
                    float mx = -1e30f;
                    for (int i = 0; i < k; i++)
                        for (int j = 0; j < k; j++) {
                            int h = ho * s - p + i;
                            int w = wo * s - p + j;
                            if (h < 0 || h >= H || w < 0 || w >= W) continue;
                            mx = fmaxf(mx, hi[(((size_t)n * C + c) * H + h) * W + w]);
                        }
                    href[(((size_t)n * C + c) * H_out + ho) * W_out + wo] = mx;
                }

    std::string detail;
    bool ok = compare_f(out, href.data(), no, 1e-5f, 1e-5f, detail);
    if (!ok)
        fprintf(stderr, "maxpool %dx%dx%dx%d k=%d s=%d p=%d: %s\n", N, C, H, W, k, s, p,
                detail.c_str());
    cuda_free_all();
    return ok;
}

extern "C" int run_spec() {
    if (!run_case(1, 1, 4, 4, 2, 2, 0, 1)) return 1;   // deterministic 2x2/s2
    if (!run_case(1, 1, 4, 4, 3, 1, 1, 2)) return 1;   // padding=1
    if (!run_case(2, 3, 8, 8, 2, 2, 0, 3)) return 1;
    if (!run_case(1, 2, 7, 5, 3, 2, 1, 4)) return 1;   // odd dims
    if (!run_case(4, 64, 256, 256, 3, 2, 1, 5)) return 1;  // perf shape
    return 0;
}
