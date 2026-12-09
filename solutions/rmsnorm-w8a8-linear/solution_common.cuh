// Fused RMSNorm + W8A8 linear (LeetGPU #149, hard): RMS-normalize each token row,
// quantize to int8 with a per-row symmetric scale, int8 x int8 GEMM with EXACT int32
// accumulation, dequantize with per-row activation scale x per-channel weight scale.
// Perf shape M=N=K=4096 (137 GFLOP of int8 work).
//
// Design (round 18, tensor path): two kernels.
//   1. quantize: one block per row; the row is staged in dynamic smem, mean-square
//      and |y|max reduced in double partials, then q = clamp(rint(y/s)) written as
//      int8 (rintf = round-to-nearest-even, matching the spec) and the row scale
//      saved. s == 0 (all-zero row) forces q = 0. (Unchanged from the dp4a round.)
//   2. int8 GEMM on the IMMA tensor cores: mma.sync.aligned.m16n8k32
//      .row.col.s32.s8.s8.s32 — the same exact-int32 numerics as __dp4a (the
//      products of two int8 values are exact and the K-sum fits int32), so the
//      tolerance gate is passed by construction, at ~10x the dp4a throughput.
//      128x128 output tile, 8 warps (one 16-row band each, 16 n-fragments),
//      TK=64 k-chunk staged as raw bytes (4B words; k-contiguous rows — the
//      mma fragment layout wants 4 consecutive k per register for BOTH operands,
//      and the W matrix's own row-major layout already is the required B^T
//      k-contiguous form: NO transpose). Hilbert tile rasterization keeps a
//      wave's Q/W slices L2-resident. Epilogue dequantizes:
//      output = (float)acc * s[row] * w_scale[col].
// Fragment layouts (delta-probed on GB10 2026-12-09, /tmp/w8a8_probe):
//   A: lane (g,t) g=l>>2 t=l&3 holds rows g/g+8 at k 4t..4t+3 and 16+4t..+3
//   B: lane (g,t) holds column g at the same two k-quads
//   D: d0=(g,2t) d1=(g,2t+1) d2=(g+8,2t) d3=(g+8,2t+1)
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

// one block per row of x
__global__ void __launch_bounds__(256)
w8a8_quantize_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                     int8_t* __restrict__ q, float* __restrict__ row_scale, int M, int K) {
    extern __shared__ float s_row[];
    int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + (size_t)row * K;
    int tid = threadIdx.x;
    for (int j = tid; j < K; j += blockDim.x) s_row[j] = xr[j];
    __syncthreads();
    // mean square (double partials)
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    double p = 0.0;
    for (int j = tid; j < K; j += blockDim.x) p += (double)s_row[j] * s_row[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, (double)p, off);
    if (lane == 0) s_red[warp] = p;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = 1.0 / sqrt(t / (double)K + 1e-6);   // rstd
    }
    __syncthreads();
    float rstd = (float)s_red[0];
    // normalized values + |y|max
    float mx = 0.0f;
    for (int j = tid; j < K; j += blockDim.x) {
        float y = s_row[j] * rstd * gamma[j];
        s_row[j] = y;
        float a = fabsf(y);
        if (a > mx) mx = a;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) s_red[warp + 1] = mx;   // reuse slots 1..8 (blockDim <= 256 -> 8 warps)
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 1; w <= (blockDim.x + 31) / 32; w++) t = fmaxf(t, s_red[w]);
        s_red[0] = t / 127.0f;   // s_i
    }
    __syncthreads();
    float s = s_red[0];
    int8_t* qr = q + (size_t)row * K;
    if (s == 0.0f) {
        for (int j = tid; j < K; j += blockDim.x) qr[j] = 0;
        row_scale[row] = 0.0f;
        return;
    }
    float inv = 1.0f / s;
    for (int j = tid; j < K; j += blockDim.x) {
        float v = rintf(s_row[j] * inv);
        v = fminf(127.0f, fmaxf(-127.0f, v));
        qr[j] = (int8_t)v;
    }
    row_scale[row] = s;
}

// ---- IMMA tensor-core GEMM ----------------------------------------------------------
// mma.sync m16n8k32: D(16x8) = A(16x32) * B(32x8) + C, exact s32 accumulate.
__device__ __forceinline__ void w8a8_mma_s8(int* d, const int* a, const int* b, const int* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

#define WB 128   // tile rows (M)
#define WN 128   // tile cols (N)
#define WK 64    // k-chunk per staging pass

__global__ void __launch_bounds__(256)
w8a8_imma_kernel(const int8_t* __restrict__ Q, const int8_t* __restrict__ W,
                 const float* __restrict__ row_scale, const float* __restrict__ w_scale,
                 float* __restrict__ output, int M, int N, int K,
                 const int* __restrict__ tile_order) {
    __shared__ int8_t sA[WB][WK];
    __shared__ int8_t sB[WN][WK];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    // Hilbert rasterization: concurrent CTAs stay 2D-local so a wave's Q/W
    // slices stay L2-resident (the 16 MB matrices are re-read 64x each in
    // strip order; the curve dedups both axes).
    const int linear = tile_order[blockIdx.x + blockIdx.y * gridDim.x];
    const int row0 = (linear / gridDim.x) * WB;
    const int col0 = (linear % gridDim.x) * WN;

    int acc[16][4];   // 16 n-fragments x 4 s32: the warp's 16x128 band
    #pragma unroll
    for (int f = 0; f < 16; f++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[f][e] = 0;

    for (int k0 = 0; k0 < K; k0 += WK) {
        // stage both tiles as 4B words: 4 consecutive k per word — exactly
        // what the mma fragment loads want, and the only contiguous
        // direction in both row-major matrices. The 4B word read needs the
        // global address 4B-aligned: row strides are K bytes, so the fast
        // path requires K%4==0 (the perf shape); everything else (and every
        // out-of-range row) takes the per-byte edge path, zero-padded.
        bool kfast = ((K & 3) == 0);
        for (int idx = tid; idx < WB * WK / 4; idx += 256) {
            int m = idx / (WK / 4), k4 = (idx % (WK / 4)) * 4;
            int gm = row0 + m, gk = k0 + k4;
            int va = 0;
            if (gm < M) {
                if (kfast && gk + 4 <= K) va = *(const int*)&Q[(size_t)gm * K + gk];
                else {
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        int8_t b = (gk + e < K) ? Q[(size_t)gm * K + gk + e] : (int8_t)0;
                        va |= (int)(unsigned char)b << (8 * e);
                    }
                }
            }
            *(int*)&sA[m][k4] = va;
        }
        for (int idx = tid; idx < WN * WK / 4; idx += 256) {
            int n = idx / (WK / 4), k4 = (idx % (WK / 4)) * 4;
            int gn = col0 + n, gk = k0 + k4;
            int vb = 0;
            if (gn < N) {
                if (kfast && gk + 4 <= K) vb = *(const int*)&W[(size_t)gn * K + gk];
                else {
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        int8_t b = (gk + e < K) ? W[(size_t)gn * K + gk + e] : (int8_t)0;
                        vb |= (int)(unsigned char)b << (8 * e);
                    }
                }
            }
            *(int*)&sB[n][k4] = vb;
        }
        __syncthreads();
        const int mrow = warp * 16 + g;
        #pragma unroll
        for (int ks = 0; ks < WK; ks += 32) {
            int av[4];
            av[0] = *(const int*)&sA[mrow][ks + 4*t];
            av[1] = *(const int*)&sA[mrow + 8][ks + 4*t];
            av[2] = *(const int*)&sA[mrow][ks + 16 + 4*t];
            av[3] = *(const int*)&sA[mrow + 8][ks + 16 + 4*t];
            #pragma unroll
            for (int f = 0; f < 16; f++) {
                int bv[2];
                int ncol = f * 8 + g;
                bv[0] = *(const int*)&sB[ncol][ks + 4*t];
                bv[1] = *(const int*)&sB[ncol][ks + 16 + 4*t];
                w8a8_mma_s8(acc[f], av, bv, acc[f]);
            }
        }
        __syncthreads();
    }
    // epilogue: dequantize. D-fragment layout: d0/d1 = row g, cols 2t/2t+1;
    // d2/d3 = row g+8 (the adjacent-pair rule from the house kernels — every
    // branch must store both members of a d-pair or columns go missing).
    #pragma unroll
    for (int f = 0; f < 16; f++) {
        int gm = row0 + warp * 16 + g;
        int gn = col0 + f * 8 + t * 2;
        if (gm < M && gn < N)
            output[(size_t)gm * N + gn] = (float)acc[f][0] * row_scale[gm] * w_scale[gn];
        if (gm < M && gn + 1 < N)
            output[(size_t)gm * N + gn + 1] = (float)acc[f][1] * row_scale[gm] * w_scale[gn + 1];
        int gm2 = gm + 8;
        if (gm2 < M && gn < N)
            output[(size_t)gm2 * N + gn] = (float)acc[f][2] * row_scale[gm2] * w_scale[gn];
        if (gm2 < M && gn + 1 < N)
            output[(size_t)gm2 * N + gn + 1] = (float)acc[f][3] * row_scale[gm2] * w_scale[gn + 1];
    }
}

// Hilbert d2xy (Warren, Hacker's Delight ch. 7-2) — same host code as the
// other round-18 tensor kernels.
static void w8a8_hilbert_d2xy(int s, unsigned d, int* xp, int* yp) {
    int rx, ry, t = d;
    *xp = *yp = 0;
    for (int i = 0; i < s; i++) {
        rx = 1 & (t / 2);
        ry = 1 & (t ^ rx);
        if (ry == 0) {
            if (rx == 1) { *xp = (1 << i) - 1 - *xp; *yp = (1 << i) - 1 - *yp; }
            int tmp = *xp; *xp = *yp; *yp = tmp;
        }
        *xp += (1 << i) * rx;
        *yp += (1 << i) * ry;
        t /= 4;
    }
}

static int w8a8_gx = 0, w8a8_gy = 0;
static int* w8a8_order = nullptr;
static size_t w8a8_order_cap = 0;

static void w8a8_ensure_hilbert_order(int gx, int gy) {
    if (gx == w8a8_gx && gy == w8a8_gy && w8a8_order) return;
    int side = 1, s = 0;
    while (side < gx || side < gy) { side <<= 1; s++; }
    size_t need = (size_t)gx * gy;
    if (need > w8a8_order_cap) {
        if (w8a8_order) cudaFree(w8a8_order);
        w8a8_order_cap = need + need / 2;
        cudaMalloc(&w8a8_order, w8a8_order_cap * 4);
    }
    // host-side build (grid sizes here are <= 64x64)
    int* h = (int*)malloc(need * 4);
    size_t cnt = 0;
    for (unsigned d = 0; d < (unsigned)side * side && cnt < need; d++) {
        int x, y;
        w8a8_hilbert_d2xy(s, d, &x, &y);
        if (x < gx && y < gy) h[cnt++] = y * gx + x;
    }
    cudaMemcpy(w8a8_order, h, need * 4, cudaMemcpyHostToDevice);
    free(h);
    w8a8_gx = gx; w8a8_gy = gy;
}

// x, gamma, W, w_scale, output are device pointers
extern "C" void solve(const float* x, const float* gamma, const int8_t* W, const float* w_scale,
                      float* output, int M, int N, int K) {
    // quantized activations + row scales cached across calls (workspace-
    // caching pattern; the per-call cudaMalloc/Free of the 16 MB q buffer
    // synchronizes and was 3-6% of total)
    static int8_t* q = nullptr;
    static float* row_scale = nullptr;
    static size_t qcap = 0, rcap = 0;
    size_t qneed = (size_t)M * K;
    if (qcap < qneed) {
        if (q) cudaFree(q);
        cudaMalloc(&q, qneed);
        qcap = qneed;
    }
    size_t rneed = (size_t)M * 4;
    if (rcap < rneed) {
        if (row_scale) cudaFree(row_scale);
        cudaMalloc(&row_scale, rneed);
        rcap = rneed;
    }
    cudaFuncSetAttribute(w8a8_quantize_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    w8a8_quantize_kernel<<<M, 256, (size_t)K * 4>>>(x, gamma, q, row_scale, M, K);
    dim3 grid((N + WN - 1) / WN, (M + WB - 1) / WB);
    w8a8_ensure_hilbert_order(grid.x, grid.y);
    w8a8_imma_kernel<<<grid, 256>>>(q, W, row_scale, w_scale, output, M, N, K, w8a8_order);
    cudaDeviceSynchronize();
}
