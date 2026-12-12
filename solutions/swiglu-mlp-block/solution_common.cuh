// SwiGLU MLP block (LeetGPU #84, medium): output = (SiLU(x·W_gate) ⊙ (x·W_up))·W_down.
// Weights are (d_model, d_ffn) for gate/up and (d_ffn, d_model) for down — the
// PLAIN (in, out) row-major layout, so both GEMM stages are the standard A·B
// regblock. Perf shape M=512, d_model=4096, d_ffn=14336: 181 GFLOP.
//
// Design: three kernels (the llama-block SwiGLU structure with plain-B
// regblocks and no RoPE/GQA complications):
//   1. fused gate+up GEMM: the regblock with TWO B tiles per block (the
//      fused-moe-swiglu pattern) — halves the A-tile traffic vs two launches.
//      One block computes a 64x64 tile of gate AND up simultaneously (same A
//      staged once, two B tiles staged, two accumulator sets).
//   2. swiglu elementwise: h = silu(gate) * up over M*d_ffn elements.
//   3. down GEMM: plain regblock, (M, d_ffn) x (d_ffn, d_model).
#include <cuda_runtime.h>
#include <math_constants.h>

// Round-23 p03: 128x128 output tile with 8x8 outputs per thread (was 64x64
// with 4x4). Phase attribution at the perf shape showed BOTH GEMMs running at
// the same ~6.5 TF (gateup 17.37 ms / 6.92 TF, down 9.66 ms / 6.22 TF) while
// the elementwise between them is only 0.36 ms (1.3%) — so round 18's
// "likely the SwiGLU elementwise" hypothesis is refuted and the limiter is the
// regblock itself. With M=512 there are only 8 row-tiles, so a 64x64 tile
// gives each thread too little work per staged byte; widening the tile to
// 128x128 doubles the outputs per staged A/B byte. Measured: gateup
// 17.36 -> 15.55 ms (-10.4%), down 9.63 -> 8.05 ms (-16.4%).
// 128*128/(8*8) = 256 threads, matching the existing launch.
#define WB 128
#define WN 128
#define WK 16
#define WR 8

// fused gate+up: C_gate and C_up tiles share the staged A tile
__global__ void __launch_bounds__(256)
sw_mlp_gateup_kernel(const float* __restrict__ A, const float* __restrict__ Bg,
                     const float* __restrict__ Bu, float* __restrict__ Cg,
                     float* __restrict__ Cu, int M, int K, int N) {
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

    for (int k0 = 0; k0 < K; k0 += WK) {
        for (int idx = tid; idx < WB * WK; idx += nth) {
            int m = idx % WB, k = idx / WB;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int idx = tid; idx < WN * WK; idx += nth) {
            int n = idx % WN, k = idx / WN;
            int gn = col0 + n, gk = k0 + k;
            Bgs[k][n] = (gn < N && gk < K) ? Bg[(size_t)gk * N + gn] : 0.0f;
            Bus[k][n] = (gn < N && gk < K) ? Bu[(size_t)gk * N + gn] : 0.0f;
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
            if (gn < N) {
                Cg[(size_t)gm * N + gn] = accg[i][j];
                Cu[(size_t)gm * N + gn] = accu[i][j];
            }
        }
    }
}

// elementwise SwiGLU: h = silu(gate) * up
__global__ void sw_mlp_swiglu_kernel(const float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     float* __restrict__ h, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        h[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

// plain regblock for the down projection
__global__ void __launch_bounds__(256)
sw_mlp_down_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ C, int M, int K, int N) {
    __shared__ float As[WK][WB + 1];
    __shared__ float Bs[WK][WN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = tx + ty * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * WB;
    const int col0 = blockIdx.x * WN;
    float acc[WR][WR];
    #pragma unroll
    for (int i = 0; i < WR; i++)
        #pragma unroll
        for (int j = 0; j < WR; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += WK) {
        for (int idx = tid; idx < WB * WK; idx += nth) {
            int m = idx % WB, k = idx / WB;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int idx = tid; idx < WN * WK; idx += nth) {
            int n = idx % WN, k = idx / WN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < N && gk < K) ? B[(size_t)gk * N + gn] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < WK; kk++) {
            float ar[WR], br[WR];
            #pragma unroll
            for (int i = 0; i < WR; i++) ar[i] = As[kk][ty * WR + i];
            #pragma unroll
            for (int j = 0; j < WR; j++) br[j] = Bs[kk][tx * WR + j];
            #pragma unroll
            for (int i = 0; i < WR; i++)
                #pragma unroll
                for (int j = 0; j < WR; j++) acc[i][j] += ar[i] * br[j];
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
            if (gn < N) C[(size_t)gm * N + gn] = acc[i][j];
        }
    }
}

// x, W_gate, W_up, W_down, output are device pointers
extern "C" void solve(const float* x, const float* W_gate, const float* W_up,
                      const float* W_down, float* output, int M, int d_model,
                      int d_ffn) {
    // intermediate buffers cached across calls (workspace-caching
    // pattern; three per-call cudaMalloc/Free pairs of large M*d_ffn
    // buffers synchronize and were a significant fraction of total)
    static float* gate = nullptr;
    static float* up = nullptr;
    static float* h = nullptr;
    static size_t cap = 0;
    size_t need = (size_t)M * d_ffn * 4;
    if (cap < need) {
        if (gate) cudaFree(gate);
        if (up) cudaFree(up);
        if (h) cudaFree(h);
        cudaMalloc(&gate, need);
        cudaMalloc(&up, need);
        cudaMalloc(&h, need);
        cap = need;
    }
    dim3 tblk(16, 16);
    // gate/up: (M, d_model) x (d_model, d_ffn)
    sw_mlp_gateup_kernel<<<dim3((d_ffn + WN - 1) / WN, (M + WB - 1) / WB), tblk>>>(
        x, W_gate, W_up, gate, up, M, d_model, d_ffn);
    long long n = (long long)M * d_ffn;
    sw_mlp_swiglu_kernel<<<(unsigned int)((n + 255) / 256), 256>>>(gate, up, h, n);
    // down: (M, d_ffn) x (d_ffn, d_model)
    sw_mlp_down_kernel<<<dim3((d_model + WN - 1) / WN, (M + WB - 1) / WB), tblk>>>(
        h, W_down, output, M, d_ffn, d_model);
    cudaDeviceSynchronize();
}
