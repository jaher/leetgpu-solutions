// INT8 quantized matmul (LeetGPU #32, medium): C = clamp(round((A-zA)(B-zB)·sA·sB/sC)+zC)
// with A (M,K) int8, B (K,N) int8, symmetric per-tensor scales, zero-points.
// Accumulate (A-zA)(B-zB) in int32 EXACTLY, then one fp32 scale-and-round
// (rintf = round-half-to-even, mandated), shift by zC, clamp to [-128,127].
// Perf shape M=8192, N=4096, K=2048: 68.7 G MACs — the dp4a regblock from
// rmsnorm-w8a8-linear (#149) with a zero-point-folded staging.
//
// Design: the k-major dp4a regblock (64x64 tile, 16x16 threads, 4x4 micro-tile,
// int8 smem tiles As[m][k]/Bs[n][k] with +4 pad). The zero-point subtraction is
// folded into the staging loop — a[m] = A[i][k] - zA written to smem as int8 —
// which is exact because both A and zA are int8 (difference in [-255, 255] fits
// int8? NO: 127-(-128) = 255 overflows int8!). So the fold runs in int and is
// stored in an int8... wrong. Instead: keep smem as RAW int8 and fold the zero
// point into the dp4a accumulation algebraically:
//   sum (a-zA)(b-zB) = sum a*b - zB*sum_a a - zA*sum_b b + K*zA*zB
// where sum_a a is the per-row A sum and sum_b b the per-column B sum. That
// needs two extra reductions... simpler and exact: widen during staging.
//   Chosen: stage (A - zA) into int16 smem tiles — 255 max magnitude fits int16
// trivially; dp4a works on int8 though. So instead: stage raw int8, and pre-
// compute NOTHING — expand the product in staging into two dp4a-friendly ops:
//   sum (a-zA)(b-zB) = sum dp4a(a,b) - zB*sum(a) - zA*sum(b) + K*zA*zB
// per output cell, which needs per-(i,j) sums of a-row and b-col — NOT free.
//
// FINAL choice: store (a - zA) as int8 IS safe when clamped: (a-zA) in
// [-255, 255] overflows int8 for |value| > 127. When zA is in range and a in
// [-128,127], a-zA spans [-255,255]. Overflow wraps and breaks exactness.
// Therefore the staging widens to int16 smem tiles (As[WB][WK+2] int16), and
// the MMA becomes scalar IMAD over int16 -> int32. That loses dp4a.
//
// Practical resolution used here: dp4a on raw (a,b) accumulates S = sum a*b
// exactly in int32. The zero-point correction needs SA(i) = sum_k a[i][k]
// (row sums of A) and SB(j) = sum_k b[k][j] (col sums of B) — both computed
// ONCE by cheap pre-pass kernels (SA: M rows, SB: N cols) and applied in the
// epilogue:
//   acc_corrected = S - zB*SA[i] - zA*SB[j] + K*zA*zB
// all int32-exact. This keeps the full dp4a data path and costs two tiny
// pre-passes (16 MB reads total at perf shape vs 68.7 G MACs GEMM).
#include <cuda_runtime.h>
#include <stdint.h>

// ---------------- pre-pass: row sums of A (SA[i]) ----------------
__global__ void __launch_bounds__(256)
iq_rowsum_kernel(const int8_t* __restrict__ A, int32_t* __restrict__ SA,
                 int M, int K) {
    int row = blockIdx.x;
    if (row >= M) return;
    const int8_t* ar = A + (size_t)row * K;
    int32_t part = 0;
    for (int j = threadIdx.x; j < K; j += blockDim.x) part += ar[j];
    __shared__ int32_t s_red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t t = 0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        SA[row] = t;
    }
}

// ---------------- pre-pass: column sums of B (SB[j]) ----------------
__global__ void __launch_bounds__(256)
iq_colsum_kernel(const int8_t* __restrict__ B, int32_t* __restrict__ SB,
                 int K, int N) {
    int col = blockIdx.x;
    if (col >= N) return;
    int32_t part = 0;
    for (int j = threadIdx.x; j < K; j += blockDim.x) part += B[(size_t)j * N + col];
    __shared__ int32_t s_red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t t = 0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        SB[col] = t;
    }
}

// ---------------- dp4a regblock with zero-point-folded epilogue ----------------
#define WB 64
#define WN 64
#define WK 16
#define WR 4

__global__ void __launch_bounds__(256)
iq_gemm_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
               const int32_t* __restrict__ SA, const int32_t* __restrict__ SB,
               int8_t* __restrict__ C,
               float sA, float sB, float sC, int zA, int zB, int zC,
               int M, int N, int K) {
    // k-major tiles: As[m][k], Bs[n][k] — 4 consecutive k's contiguous for dp4a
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
            As[m][k] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0;
        }
        for (int idx = tid; idx < WN * WK; idx += nth) {
            int n = idx % WN, k = idx / WN;
            int gn = col0 + n, gk = k0 + k;
            Bs[n][k] = (gn < N && gk < K) ? B[(size_t)gk * N + gn] : 0;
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
    // epilogue: zero-point fold + dequant/requant + rintf (half-to-even) + clamp
    // sum (a-zA)(b-zB) = S - zB*SA[i] - zA*SB[j] + K*zA*zB   (all int32-exact)
    #pragma unroll
    for (int i = 0; i < WR; i++) {
        int gm = row0 + ty * WR + i;
        if (gm >= M) continue;
        int32_t sa = SA[gm];
        #pragma unroll
        for (int j = 0; j < WR; j++) {
            int gn = col0 + tx * WR + j;
            if (gn < N) {
                int32_t corr = acc[i][j] - (int32_t)zB * sa - (int32_t)zA * SB[gn]
                             + (int32_t)zA * zB * (int32_t)K;
                float scaled = (float)corr * (sA * sB / sC);
                float r = rintf(scaled) + (float)zC;
                r = fminf(127.0f, fmaxf(-128.0f, r));
                C[(size_t)gm * N + gn] = (int8_t)r;
            }
        }
    }
}

// A, B, C are device pointers (int8); scales/zero-points are scalars
extern "C" void solve(const int8_t* A, const int8_t* B, int8_t* C,
                      float scale_A, float scale_B, float scale_C,
                      int zero_point_A, int zero_point_B, int zero_point_C,
                      int M, int N, int K) {
    int32_t *SA, *SB;
    cudaMalloc(&SA, (size_t)M * 4);
    cudaMalloc(&SB, (size_t)N * 4);
    iq_rowsum_kernel<<<M, 256>>>(A, SA, M, K);
    iq_colsum_kernel<<<N, 256>>>(B, SB, K, N);
    dim3 block(16, 16);
    dim3 grid((N + WN - 1) / WN, (M + WB - 1) / WB);
    iq_gemm_kernel<<<grid, block>>>(A, B, SA, SB, C,
                                    scale_A, scale_B, scale_C,
                                    zero_point_A, zero_point_B, zero_point_C,
                                    M, N, K);
    cudaDeviceSynchronize();
    cudaFree(SA);
    cudaFree(SB);
}
