// Spec: INT4 Weight-Only Quantized MatMul (medium)
// LeetGPU challenge 81: y = x · dequant(w_q, scales), fp16 x/y, fp32 acc.
// HIGH nibble = even k, LOW = odd k; value = nibble - 8.
// tol 0.01. Perf: 4096^3, group_size=128.
// Signature: solve(const half* x, const unsigned char* w_q, const half* scales,
//                  half* y, int M, int N, int K, int group_size)
#include "../spec.h"
#include <cstdio>
#include <random>
#include <string>

extern "C" void solve(const unsigned short* x, const unsigned char* w_q,
                      const unsigned short* scales, unsigned short* y, int M, int N, int K,
                      int group_size);

extern "C" int run_spec() {
    struct Case { int M, N, K, G; };
    const Case cases[] = {
        {1, 1, 4, 2}, {2, 3, 8, 4}, {16, 16, 32, 8}, {32, 64, 128, 32},
        {64, 64, 128, 128},   // group == K (one scale per row)
        {256, 256, 256, 64},
        {512, 512, 512, 128}, // reduced perf shape (CPU ref cost)
    };
    for (const Case& c : cases) {
        size_t nx = (size_t)c.M * c.K, nw = (size_t)c.N * (c.K / 2), ns = (size_t)c.N * (c.K / c.G),
               ny = (size_t)c.M * c.N;
        unsigned short* X = cuda_malloc_h(nx);
        unsigned char* W = (unsigned char*)cuda_malloc_f((nw + 3) / 4);
        unsigned short* S = cuda_malloc_h(ns);
        unsigned short* Y = cuda_malloc_h(ny);
        // x fp16 in [-2,2]; nibbles uniform [0,15]; scales fp16 [0.01, 0.1]
        fill_random_h(X, nx, -2.0f, 2.0f, (unsigned)(c.M * 7 + c.K));
        {
            unsigned s = (unsigned)(c.N * 13 + c.K);
            std::vector<unsigned char> hw(nw);
            for (size_t i = 0; i < nw; i++) {
                s = s * 1103515245u + 12345u;
                unsigned hi = (s >> 16) & 0xF;
                s = s * 1103515245u + 12345u;
                unsigned lo = (s >> 16) & 0xF;
                hw[i] = (unsigned char)((hi << 4) | lo);
            }
            cuda_memcpy_h2d(W, hw.data(), nw);
        }
        fill_random_h(S, ns, 0.01f, 0.1f, (unsigned)(c.N + c.K * 3));

        solve(X, W, S, Y, c.M, c.N, c.K, c.G);
        cuda_sync();

        std::vector<float> hx, hs, href(ny, 0.0f);
        download_h(X, nx, hx);
        download_h(S, ns, hs);
        std::vector<unsigned char> hw(nw);
        cuda_memcpy_d2h(hw.data(), W, nw);
        for (int m = 0; m < c.M; m++)
            for (int n = 0; n < c.N; n++) {
                double acc = 0.0;
                for (int k = 0; k < c.K; k++) {
                    unsigned char byte = hw[(size_t)n * (c.K / 2) + k / 2];
                    int nib = (k & 1) ? (byte & 0xF) : ((byte >> 4) & 0xF);
                    float w = (float)(nib - 8) * hs[(size_t)n * (c.K / c.G) + k / c.G];
                    acc += (double)hx[(size_t)m * c.K + k] * w;
                }
                href[(size_t)m * c.N + n] = (float)acc;
            }

        std::string detail;
        bool ok = compare_h(Y, href.data(), ny, 0.05f, 0.01f, detail);
        if (!ok)
            fprintf(stderr, "int4-matmul %dx%dx%d g=%d: %s\n", c.M, c.N, c.K, c.G, detail.c_str());
        cuda_free_all();
        if (!ok) return 1;
    }
    return 0;
}
