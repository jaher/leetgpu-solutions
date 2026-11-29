// Spec: FP8 block-scaled GEMM (hard)
// LeetGPU challenge 140: y(fp16) = dec(x_q)*xscale x dec(w_q)*wscale^T, per-128 blocks.
// Tolerance: fp16 output with fp32 accumulate — 1e-2 relative on the half values plus
// a small absolute floor.
// Perf: M=2048, N=4096, K=4096.
// Signature: solve(x_q, x_scales, w_q, w_scales, y, M, N, K)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <cuda_fp16.h>

extern "C" void solve(const uint8_t* x_q, const float* x_scales, const uint8_t* w_q,
                      const float* w_scales, __half* y, int M, int N, int K);

// host E4M3 decode
static float e4m3_host(uint8_t b) {
    unsigned sign = (b >> 7) & 1u;
    unsigned exp = (b >> 3) & 0xFu;
    unsigned man = b & 7u;
    float v;
    if (exp == 0) v = (float)man / 8.0f * 0.015625f;
    else if (exp == 15 && man == 7) v = NAN;
    else v = (1.0f + (float)man / 8.0f) * exp2f((float)exp - 7.0f);
    return sign ? -v : v;
}

static bool run_case(const std::vector<uint8_t>& xq, const std::vector<float>& xs,
                     const std::vector<uint8_t>& wq, const std::vector<float>& ws,
                     int M, int N, int K, const char* tag) {
    int* d_xq = cuda_malloc_i(xq.size());
    int* d_xs = (int*)cuda_malloc_f(xs.size());
    int* d_wq = cuda_malloc_i(wq.size());
    int* d_ws = (int*)cuda_malloc_f(ws.size());
    int* d_y = (int*)cuda_malloc_f((size_t)M * N);   // half-sized? cuda_malloc_f gives floats; allocate halves as bytes
    // use raw bytes: half buffer = M*N*2 bytes
    cudaFree(d_y);
    __half* d_yh; cudaMalloc(&d_yh, (size_t)M * N * 2);
    cuda_memcpy_h2d(d_xq, xq.data(), xq.size());
    cuda_memcpy_h2d(d_xs, xs.data(), xs.size() * 4);
    cuda_memcpy_h2d(d_wq, wq.data(), wq.size());
    cuda_memcpy_h2d(d_ws, ws.data(), ws.size() * 4);
    solve((uint8_t*)d_xq, (float*)d_xs, (uint8_t*)d_wq, (float*)d_ws, d_yh, M, N, K);
    cuda_sync();
    // double reference
    std::vector<double> ref((size_t)M * N, 0.0);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k0 = 0; k0 < K; k0 += 128) {
                double blk = 0;
                for (int k = k0; k < k0 + 128; k++) {
                    double xv = (double)e4m3_host(xq[(size_t)m * K + k]) * xs[(size_t)m * (K / 128) + k0 / 128];
                    double wv = (double)e4m3_host(wq[(size_t)n * K + k]) * ws[(size_t)n * (K / 128) + k0 / 128];
                    blk += xv * wv;
                }
                acc += blk;
            }
            ref[(size_t)m * N + n] = acc;
        }
    std::vector<__half> got((size_t)M * N);
    cudaMemcpy(got.data(), d_yh, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        float g = __half2float(got[i]);
        double r = ref[i];
        float df = fabsf(g - (float)r);
        if (df > 0.05f + 2e-3f * (float)fabs(r)) { if (first == SIZE_MAX) first = i; bad++; if (df > worst) worst = df; }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d N=%d K=%d: %s", tag, M, N, K, ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[%zu] got %g want %g worst %g)", bad, first,
               first == SIZE_MAX ? 0.f : __half2float(got[fi]),
               first == SIZE_MAX ? 0.f : (float)ref[fi], worst);
    }
    printf("\n");
    cuda_free_all();
    cudaFree(d_yh);
    return ok;
}

extern "C" int run_spec() {
    std::mt19937 rng(71);
    auto enc_e4m3 = [&](float v) -> uint8_t {
        // encode float to e4m3 (fn): nearest of the 254 finite values
        if (v == 0.0f) return 0;
        uint8_t sign = v < 0 ? 0x80 : 0;
        v = fabsf(v);
        int e = 0;
        while (v >= 2.0f && e < 15) { v *= 0.5f; e++; }
        while (v < 1.0f && e > -6) { v *= 2.0f; e--; }
        if (e < 0) return sign;                          // underflow to subnormal/0
        int man = (int)((v - 1.0f) * 8.0f + 0.5f);
        if (man > 7) { man = 0; e++; }
        if (e > 15) return sign | 0x78;                  // clamp to max normal
        return (uint8_t)(sign | ((unsigned)e << 3) | man);
    };
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // statement example: K=128, scales 1
    {
        std::vector<uint8_t> xq = std::vector<uint8_t>(256);
        for (int k = 0; k < 128; k++) { xq[k] = 0x38; xq[128 + k] = 0x30; }
        std::vector<uint8_t> wq = std::vector<uint8_t>(256);
        for (int k = 0; k < 128; k++) { wq[k] = 0x40; wq[128 + k] = 0xB8; }
        std::vector<float> xs(2 * 1, 1.0f), ws(2 * 1, 1.0f);
        // check against hand-computed [256, -128; 128, -64]
        int* d_xq = cuda_malloc_i(256); int* d_xs = (int*)cuda_malloc_f(2);
        int* d_wq = cuda_malloc_i(256); int* d_ws = (int*)cuda_malloc_f(2);
        __half* d_yh; cudaMalloc(&d_yh, 4 * 2);
        cuda_memcpy_h2d(d_xq, xq.data(), 256);
        cuda_memcpy_h2d(d_xs, xs.data(), 8);
        cuda_memcpy_h2d(d_wq, wq.data(), 256);
        cuda_memcpy_h2d(d_ws, ws.data(), 8);
        solve((uint8_t*)d_xq, (float*)d_xs, (uint8_t*)d_wq, (float*)d_ws, d_yh, 2, 2, 128);
        cuda_sync();
        std::vector<__half> got(4);
        cudaMemcpy(got.data(), d_yh, 8, cudaMemcpyDeviceToHost);
        float want[4] = {256.0f, -128.0f, 128.0f, -64.0f};
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(__half2float(got[i]) - want[i]) > 0.25f) { printf("example: [%d] got %g want %g\n", i, __half2float(got[i]), want[i]); ok = false; }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all();
        cudaFree(d_yh);
        if (!ok) return 1;
    }
    // small random with varied scales
    {
        int M = 4, N = 6, K = 256;
        std::vector<uint8_t> xq((size_t)M * K), wq((size_t)N * K);
        std::vector<float> xs((size_t)M * (K / 128)), ws((size_t)N * (K / 128));
        for (auto& b : xq) b = enc_e4m3(nd(rng));
        for (auto& b : wq) b = enc_e4m3(nd(rng));
        std::uniform_real_distribution<float> sd(0.01f, 4.0f);
        for (auto& s : xs) s = sd(rng);
        for (auto& s : ws) s = sd(rng);
        if (!run_case(xq, xs, wq, ws, M, N, K, "small")) return 1;
    }
    // odd M/N (tile edge cases)
    {
        int M = 5, N = 3, K = 384;
        std::vector<uint8_t> xq((size_t)M * K), wq((size_t)N * K);
        std::vector<float> xs((size_t)M * (K / 128)), ws((size_t)N * (K / 128));
        for (auto& b : xq) b = enc_e4m3(nd(rng));
        for (auto& b : wq) b = enc_e4m3(nd(rng));
        std::uniform_real_distribution<float> sd(0.01f, 4.0f);
        for (auto& s : xs) s = sd(rng);
        for (auto& s : ws) s = sd(rng);
        if (!run_case(xq, xs, wq, ws, M, N, K, "odd-mn")) return 1;
    }
    // M=N=1 (single element)
    {
        std::vector<uint8_t> xq(256, 0x38), wq(256, 0x40);
        std::vector<float> xs(2, 1.0f), ws(2, 1.0f);
        if (!run_case(xq, xs, wq, ws, 1, 1, 256, "1x1")) return 1;
    }
    // perf shape
    {
        int M = 2048, N = 4096, K = 4096;
        std::vector<uint8_t> xq((size_t)M * K), wq((size_t)N * K);
        std::vector<float> xs((size_t)M * (K / 128)), ws((size_t)N * (K / 128));
        for (auto& b : xq) b = enc_e4m3(nd(rng));
        for (auto& b : wq) b = enc_e4m3(nd(rng));
        std::uniform_real_distribution<float> sd(0.01f, 4.0f);
        for (auto& s : xs) s = sd(rng);
        for (auto& s : ws) s = sd(rng);
        if (!run_case(xq, xs, wq, ws, M, N, K, "perf-shape")) return 1;
    }
    printf("fp8-block-scaled-gemm: all ok\n");
    return 0;
}
