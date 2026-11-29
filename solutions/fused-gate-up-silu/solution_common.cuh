// Fused gate-up projection with SiLU (LeetGPU #146, hard): x (M,H) times
// W_gate_up (H, 2I) with the gate half in columns [0,I) and the up half in
// [I,2I); epilogue SiLU(gate)·up written directly to output (M,I) — the 2I
// intermediate never reaches HBM. fp32 accumulation mandated.
// Perf shape M=4096, H=4096, I=11008: 738 GFLOP (Llama-3-8B widths).
//
// Design: the #84 fused-two-B-tile regblock with the up tile at column offset
// I: one 64x64 block stages A once, stages Bs_gate[k][n] = W[gk·2I + col0+n]
// and Bs_up[k][n] = W[gk·2I + I + col0+n], runs two accumulator sets, and the
// epilogue computes silu(accg)·accu directly. Both tiles of a pair live in
// the same row of blocks, so no second pass over A is needed.
#include <cuda_runtime.h>
#include <math_constants.h>

#define WB 64
#define WN 64
#define WK 16
#define WR 4

__global__ void __launch_bounds__(256)
fgu_kernel(const float* __restrict__ x, const float* __restrict__ W,
           float* __restrict__ out, int M, int H, int I) {
    __shared__ float As[WK][WB + 1];
    __shared__ float Bgs[WK][WN + 1];
    __shared__ float Bus[WK][WN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = tx + ty * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * WB;
    const int col0 = blockIdx.x * WN;
    float accg[WR][WR], accu[WR][WR];
    #pragma unroll
    for (int i = 0; i < WR; i++)
        #pragma unroll
        for (int j = 0; j < WR; j++) { accg[i][j] = 0.0f; accu[i][j] = 0.0f; }

    for (int k0 = 0; k0 < H; k0 += WK) {
        for (int idx = tid; idx < WB * WK; idx += nth) {
            int m = idx % WB, k = idx / WB;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < H) ? x[(size_t)gm * H + gk] : 0.0f;
        }
        for (int idx = tid; idx < WN * WK; idx += nth) {
            int n = idx % WN, k = idx / WN;
            int gn = col0 + n, gk = k0 + k;
            Bgs[k][n] = (gn < I && gk < H) ? W[(size_t)gk * (2 * I) + gn] : 0.0f;
            Bus[k][n] = (gn < I && gk < H) ? W[(size_t)gk * (2 * I) + I + gn] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < WK; kk++) {
            float ar[WR], bg[WR], bu[WR];
            #pragma unroll
            for (int i = 0; i < WR; i++) ar[i] = As[kk][ty * WR + i];
            #pragma unroll
            for (int j = 0; j < WR; j++) { bg[j] = Bgs[kk][tx * WR + j]; bu[j] = Bus[kk][tx * WR + j]; }
            #pragma unroll
            for (int i = 0; i < WR; i++)
                #pragma unroll
                for (int j = 0; j < WR; j++) {
                    accg[i][j] += ar[i] * bg[j];
                    accu[i][j] += ar[i] * bu[j];
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < WR; i++) {
        int gm = row0 + ty * WR + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < WR; j++) {
            int gn = col0 + tx * WR + j;
            if (gn < I) {
                float g = accg[i][j];
                out[(size_t)gm * I + gn] = (g / (1.0f + __expf(-g))) * accu[i][j];
            }
        }
    }
}

// x, W_gate_up, output are device pointers
extern "C" void solve(const float* x, const float* W_gate_up, float* output,
                      int M, int H, int I) {
    dim3 tblk(16, 16);
    dim3 grid((I + WN - 1) / WN, (M + WB - 1) / WB);
    fgu_kernel<<<grid, tblk>>>(x, W_gate_up, output, M, H, I);
    cudaDeviceSynchronize();
}
