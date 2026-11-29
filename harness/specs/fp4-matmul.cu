// Spec: NVFP4 matrix multiplication (hard)
// LeetGPU challenge 89: y(fp16) = alpha * dec(x_q)*xscale x dec(w_q)*wscale^T,
// per-16 FP4 blocks with E4M3 scales. FP4 E2M1 nibble table per statement;
// high nibble = even k, low nibble = odd k.
// Reference: CPU double (fp4/e4m3 values are exact in double — full-precision
// reference is the right class here since the operands are exact low-precision
// values; only the fp32 accumulation and fp16 rounding introduce error).
// Tolerance 0.1 + 5e-2 rel (matches the platform's atol/rtol).
// Perf: M=2048, N=18432, K=3072.
// Signature: solve(x_q, x_scales, w_q, w_scales, alpha, y, M, N, K)
#include "../spec.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <cuda_fp16.h>

extern "C" void solve(const uint8_t* x_q, const uint8_t* x_scales, const uint8_t* w_q,
                      const uint8_t* w_scales, float alpha, __half* y, int M, int N, int K);

static const float FP4_TBL[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                  -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

static float fp4_val(uint8_t nib) { return FP4_TBL[nib & 0xF]; }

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

static bool run_case(const std::vector<uint8_t>& xq, const std::vector<uint8_t>& xs,
                     const std::vector<uint8_t>& wq, const std::vector<uint8_t>& ws,
                     float alpha, int M, int N, int K, const char* tag) {
    int* d_xq = cuda_malloc_i(xq.size());
    int* d_xs = cuda_malloc_i(xs.size());
    int* d_wq = cuda_malloc_i(wq.size());
    int* d_ws = cuda_malloc_i(ws.size());
    __half* d_yh; cudaMalloc(&d_yh, (size_t)M * N * 2);
    cuda_memcpy_h2d(d_xq, xq.data(), xq.size());
    cuda_memcpy_h2d(d_xs, xs.data(), xs.size());
    cuda_memcpy_h2d(d_wq, wq.data(), wq.size());
    cuda_memcpy_h2d(d_ws, ws.data(), ws.size());
    solve((uint8_t*)d_xq, (uint8_t*)d_xs, (uint8_t*)d_wq, (uint8_t*)d_ws, alpha, d_yh, M, N, K);
    cuda_sync();
    // sampled double reference (full sweep would be 2048*18432*3072 = 116 G mults;
    // sample rows/cols deterministically and check every sampled cell)
    const int SROWS = 8, SCOLS = 8;
    int rows[SROWS], cols[SCOLS];
    for (int i = 0; i < SROWS; i++) rows[i] = (int)((long long)i * M / SROWS);
    for (int i = 0; i < SCOLS; i++) cols[i] = (int)((long long)i * N / SCOLS);
    int bad = 0; size_t first = SIZE_MAX; float worst = 0.0f;
    std::vector<__half> got((size_t)M * N);
    cudaMemcpy(got.data(), d_yh, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    for (int ri = 0; ri < SROWS; ri++) {
        int m = rows[ri];
        for (int ci = 0; ci < SCOLS; ci++) {
            int n = cols[ci];
            double acc = 0;
            for (int k0 = 0; k0 < K; k0 += 16) {
                double blk = 0;
                uint8_t sxA = xs[(size_t)m * (K / 16) + k0 / 16];
                uint8_t swB = ws[(size_t)n * (K / 16) + k0 / 16];
                float sxa = e4m3_host(sxA), swb = e4m3_host(swB);
                for (int k = k0; k < k0 + 16; k++) {
                    uint8_t px = xq[(size_t)m * (K / 2) + k / 2];
                    uint8_t pw = wq[(size_t)n * (K / 2) + k / 2];
                    float xv = fp4_val((k & 1) ? (px & 0xF) : (px >> 4)) * sxa;
                    float wv = fp4_val((k & 1) ? (pw & 0xF) : (pw >> 4)) * swb;
                    blk += (double)xv * wv;
                }
                acc += blk;
            }
            acc *= (double)alpha;
            float g = __half2float(got[(size_t)m * N + n]);
            float df = fabsf(g - (float)acc);
            if (df > 0.1f + 5e-2f * (float)fabs(acc)) {
                if (first == SIZE_MAX) first = (size_t)m * N + n;
                bad++; if (df > worst) worst = df;
            }
        }
    }
    bool ok = bad == 0;
    printf("%-12s M=%d N=%d K=%d a=%g: %s", tag, M, N, K, alpha, ok ? "ok" : "FAIL");
    if (!ok) {
        size_t fi = (first == SIZE_MAX) ? 0 : first;
        printf(" (bad=%d first=[%zu] got %g worst %g)", bad, first,
               first == SIZE_MAX ? 0.f : __half2float(got[fi]), worst);
    }
    printf("\n");
    cuda_free_all();
    cudaFree(d_yh);
    return ok;
}

// fill packed fp4 with a random payload
static void fill_fp4(std::vector<uint8_t>& q, unsigned& seed) {
    for (auto& b : q) {
        unsigned hi = (rand_r(&seed) >> 8) & 0xF;
        unsigned lo = (rand_r(&seed) >> 8) & 0xF;
        b = (uint8_t)((hi << 4) | lo);
    }
}
static void fill_scales(std::vector<uint8_t>& s, unsigned& seed) {
    // scales in [0.5, 2.0] — the platform's generator range (1.5x+0.5).
    // E4M3 encoding: the 4-bit exponent field is BIASED by 7 (field = e + 7;
    // e4m3_host decodes (1+man/8)*2^(field-7)). Storing the raw power-of-2
    // exponent instead produces garbage bytes that decode up to 448 and
    // overflow the fp16 output. Values below 1.0 land on normal exponents
    // (field >= 1); the subnormal branch is dead for this range but kept
    // for safety.
    for (auto& b : s) {
        float v = 0.5f + 1.5f * (rand_r(&seed) % 1000) / 1000.0f;
        int e = 0; float t = v;
        while (t >= 2.0f && e < 15) { t *= 0.5f; e++; }
        while (t < 1.0f && e > -9) { t *= 2.0f; e--; }
        if (e < -6) { b = 0; continue; }              // below subnormal range
        int man = (int)((t - 1.0f) * 8.0f + 0.5f);
        if (man > 7) { man = 0; e++; }
        int field = e + 7;                            // BIAS — the whole bug
        if (field > 15) { b = 0x7E; continue; }       // clamp to max normal 448
        if (field <= 0) {                             // subnormal: v = man/8 * 2^-6
            int sm = (int)(v * 512.0f + 0.5f);
            if (sm > 7) sm = 7;
            b = (uint8_t)sm;
            continue;
        }
        b = (uint8_t)(((unsigned)field << 3) | man);
    }
}

extern "C" int run_spec() {
    unsigned seed = 89;
    // statement example: M=N=2, K=16, alpha=1
    {
        std::vector<uint8_t> xq = {0x22,0x22,0x22,0x22,0x22,0x22,0x22,0x22,
                                   0x11,0x11,0x11,0x11,0x11,0x11,0x11,0x11};
        std::vector<uint8_t> wq = {0x44,0x44,0x44,0x44,0x44,0x44,0x44,0x44,
                                   0xAA,0xAA,0xAA,0xAA,0xAA,0xAA,0xAA,0xAA};
        std::vector<uint8_t> xs(2, 0x38), ws(2, 0x38);
        int* d_xq = cuda_malloc_i(16); int* d_xs = cuda_malloc_i(2);
        int* d_wq = cuda_malloc_i(16); int* d_ws = cuda_malloc_i(2);
        __half* d_yh; cudaMalloc(&d_yh, 4 * 2);
        cuda_memcpy_h2d(d_xq, xq.data(), 16); cuda_memcpy_h2d(d_xs, xs.data(), 2);
        cuda_memcpy_h2d(d_wq, wq.data(), 16); cuda_memcpy_h2d(d_ws, ws.data(), 2);
        solve((uint8_t*)d_xq, (uint8_t*)d_xs, (uint8_t*)d_wq, (uint8_t*)d_ws, 1.0f, d_yh, 2, 2, 16);
        cuda_sync();
        std::vector<__half> got(4);
        cudaMemcpy(got.data(), d_yh, 8, cudaMemcpyDeviceToHost);
        float want[4] = {32.0f, -16.0f, 16.0f, -8.0f};
        bool ok = true;
        for (int i = 0; i < 4; i++)
            if (fabsf(__half2float(got[i]) - want[i]) > 0.25f) {
                printf("example: [%d] got %g want %g\n", i, __half2float(got[i]), want[i]); ok = false;
            }
        printf("%-12s %s\n", "example", ok ? "ok" : "FAIL");
        cuda_free_all(); cudaFree(d_yh);
        if (!ok) return 1;
    }
    // tiny: 1x2, K=16, zero payload (all-zero nibbles)
    {
        int M = 1, N = 2, K = 16;
        std::vector<uint8_t> xq((size_t)M * K / 2, 0x00), wq((size_t)N * K / 2);
        std::vector<uint8_t> xs((size_t)M * (K / 16), 0x38), ws((size_t)N * (K / 16));
        fill_fp4(wq, seed); fill_scales(ws, seed);
        if (!run_case(xq, xs, wq, ws, 1.0f, M, N, K, "zero-x")) return 1;
    }
    // tiny: 3x5, K=32 (two blocks per row)
    {
        int M = 3, N = 5, K = 32;
        std::vector<uint8_t> xq((size_t)M * K / 2), wq((size_t)N * K / 2);
        std::vector<uint8_t> xs((size_t)M * (K / 16)), ws((size_t)N * (K / 16));
        fill_fp4(xq, seed); fill_fp4(wq, seed);
        fill_scales(xs, seed); fill_scales(ws, seed);
        if (!run_case(xq, xs, wq, ws, 1.0f, M, N, K, "tiny")) return 1;
    }
    // small: 30x50, K=64 — odd tile edges (the fp8 odd-mn case)
    {
        int M = 30, N = 50, K = 64;
        std::vector<uint8_t> xq((size_t)M * K / 2), wq((size_t)N * K / 2);
        std::vector<uint8_t> xs((size_t)M * (K / 16)), ws((size_t)N * (K / 16));
        fill_fp4(xq, seed); fill_fp4(wq, seed);
        fill_scales(xs, seed); fill_scales(ws, seed);
        if (!run_case(xq, xs, wq, ws, 0.125f, M, N, K, "odd-mn")) return 1;
    }
    // 128x128, K=256, negative alpha
    {
        int M = 128, N = 128, K = 256;
        std::vector<uint8_t> xq((size_t)M * K / 2), wq((size_t)N * K / 2);
        std::vector<uint8_t> xs((size_t)M * (K / 16)), ws((size_t)N * (K / 16));
        fill_fp4(xq, seed); fill_fp4(wq, seed);
        fill_scales(xs, seed); fill_scales(ws, seed);
        if (!run_case(xq, xs, wq, ws, -2.0f, M, N, K, "neg-alpha")) return 1;
    }
    // 255x100, K=128, alpha=0.125 (platform functional shape)
    {
        int M = 255, N = 100, K = 128;
        std::vector<uint8_t> xq((size_t)M * K / 2), wq((size_t)N * K / 2);
        std::vector<uint8_t> xs((size_t)M * (K / 16)), ws((size_t)N * (K / 16));
        fill_fp4(xq, seed); fill_fp4(wq, seed);
        fill_scales(xs, seed); fill_scales(ws, seed);
        if (!run_case(xq, xs, wq, ws, 0.125f, M, N, K, "255x100")) return 1;
    }
    // moderate: 512x1024, K=1024, alpha=1/64 (attention-projection shape)
    {
        int M = 512, N = 1024, K = 1024;
        std::vector<uint8_t> xq((size_t)M * K / 2), wq((size_t)N * K / 2);
        std::vector<uint8_t> xs((size_t)M * (K / 16)), ws((size_t)N * (K / 16));
        fill_fp4(xq, seed); fill_fp4(wq, seed);
        fill_scales(xs, seed); fill_scales(ws, seed);
        if (!run_case(xq, xs, wq, ws, 1.0f / 64.0f, M, N, K, "moderate")) return 1;
    }
    // perf shape M=2048, N=18432, K=3072 — sampled cells
    {
        int M = 2048, N = 18432, K = 3072;
        std::vector<uint8_t> xq((size_t)M * K / 2), wq((size_t)N * K / 2);
        std::vector<uint8_t> xs((size_t)M * (K / 16)), ws((size_t)N * (K / 16));
        fill_fp4(xq, seed); fill_fp4(wq, seed);
        fill_scales(xs, seed); fill_scales(ws, seed);
        if (!run_case(xq, xs, wq, ws, 1.0f / 64.0f, M, N, K, "perf-shape")) return 1;
    }
    printf("fp4-matmul: all ok\n");
    return 0;
}
