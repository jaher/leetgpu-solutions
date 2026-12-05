// Fused RMSNorm + W8A8 linear (LeetGPU #149, hard): RMS-normalize each token row,
// quantize to int8 with a per-row symmetric scale, int8 x int8 GEMM with EXACT int32
// accumulation, dequantize with per-row activation scale x per-channel weight scale.
// Perf shape M=N=K=4096 (137 GFLOP of int8 work).
//
// Design: two kernels.
//   1. quantize: one block per row; the row is staged in dynamic smem, mean-square
//      and |y|max reduced in double partials, then q = clamp(rint(y/s)) written as
//      int8 (rintf = round-to-nearest-even, matching the spec) and the row scale
//      saved. s == 0 (all-zero row) forces q = 0.
//   2. int8 GEMM: the regblock structure with int8 smem tiles and __dp4a — four
//      products per instruction, int32 accumulators (exact). Epilogue dequantizes:
//      output = (float)acc * s[row] * w_scale[col].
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

// int8 x int8 regblock with __dp4a and int32 accumulators
#define WB 64
#define WN 64
#define WK 16
#define WR 4

__global__ void __launch_bounds__(256)
w8a8_gemm_kernel(const int8_t* __restrict__ Q, const int8_t* __restrict__ W,
                 const float* __restrict__ row_scale, const float* __restrict__ w_scale,
                 float* __restrict__ output, int M, int N, int K) {
    // k-major tiles: As[m][k] so 4 consecutive k's are contiguous for dp4a
    __shared__ int8_t As[WB][WK + 4];
    __shared__ int8_t Bs[WN][WK + 4];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * WB;
    const int col0 = blockIdx.x * WN;
    int acc[WR][WR];
    #pragma unroll
    for (int i = 0; i < WR; i++)
        #pragma unroll
        for (int j = 0; j < WR; j++) acc[i][j] = 0;
    for (int k0 = 0; k0 < K; k0 += WK) {
        for (int idx = tid; idx < WB * WK; idx += nth) {
            int m = idx % WB, k = idx / WB;
            int gm = row0 + m, gk = k0 + k;
            As[m][k] = (gm < M && gk < K) ? Q[(size_t)gm * K + gk] : 0;
        }
        for (int idx = tid; idx < WN * WK; idx += nth) {
            int n = idx % WN, k = idx / WN;
            int gn = col0 + n, gk = k0 + k;
            Bs[n][k] = (gn < N && gk < K) ? W[(size_t)gn * K + gk] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < WK; kk += 4) {
            int av[WR], bv[WR];
            #pragma unroll
            for (int i = 0; i < WR; i++) av[i] = *(const int*)&As[ty * WR + i][kk];
            #pragma unroll
            for (int j = 0; j < WR; j++) bv[j] = *(const int*)&Bs[tx * WR + j][kk];
            #pragma unroll
            for (int i = 0; i < WR; i++)
                #pragma unroll
                for (int j = 0; j < WR; j++)
                    acc[i][j] = __dp4a(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < WR; i++) {
        int gm = row0 + ty * WR + i;
        if (gm >= M) continue;
        float s = row_scale[gm];
        #pragma unroll
        for (int j = 0; j < WR; j++) {
            int gn = col0 + tx * WR + j;
            if (gn < N)
                output[(size_t)gm * N + gn] = (float)acc[i][j] * s * w_scale[gn];
        }
    }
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
    dim3 block(16, 16);
    dim3 grid((N + WN - 1) / WN, (M + WB - 1) / WB);
    w8a8_gemm_kernel<<<grid, block>>>(q, W, row_scale, w_scale, output, M, N, K);
    cudaDeviceSynchronize();
}
