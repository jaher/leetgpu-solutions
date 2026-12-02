// MoE expert weight gradient (LeetGPU #155, medium): dW[g] = X[s:e]^T x dY[s:e] for
// G contiguous row groups (ragged reduction dim = tokens per expert; empty groups
// write zeros). Perf shape G=64, M_total=32768, K=1024, N=512 — 64 groups x 1024x512
// outputs = 32M floats (128 MB written).
//
// Design: one block per (group, 64x64 output tile). The block reads its group's
// offsets from global, then runs the proven fp32 regblock SGEMM with the transpose
// folded into the A-stage: As[k][m_local] = X[s+m][k] (A^T view of the group's rows),
// B staged straight from dY. Reduction over the group's row count (ragged, possibly
// zero). Empty groups: a dedicated zero-fill kernel covers dW (every element written,
// un-initialized buffer), and the GEMM path simply skips empty groups.
#include <cuda_runtime.h>

#define MBM 64
#define MBN 64
#define MBK 16
#define MRT 4

// dW[g] tile = Xg^T (K x rows) * dYg (rows x N): C(k,n) = sum_m X[s+m][k] * dY[s+m][n]
__global__ void __launch_bounds__(256)
moe_dW_kernel(const float* __restrict__ X, const float* __restrict__ dY,
              const int* __restrict__ group_offsets, float* __restrict__ dW,
              int G, int K, int N) {
    __shared__ float As[MBK][MBM + 1];   // A^T tile: As[m][k] = X[s+m0+m][k0+k]
                                         // (first index = reduction dim = tokens!)
    __shared__ float Bs[MBK][MBN + 1];   // B tile: Bs[m][n] = dY[s+m0+m][n0+n]
    int g = blockIdx.z;
    int s = group_offsets[g], e = group_offsets[g + 1];
    int rows = e - s;
    if (rows <= 0) return;               // zero-fill kernel covers empty groups
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int k0 = blockIdx.y * MBM;     // K tile
    const int n0 = blockIdx.x * MBN;     // N tile
    float acc[MRT][MRT];
    #pragma unroll
    for (int i = 0; i < MRT; i++)
        #pragma unroll
        for (int j = 0; j < MRT; j++) acc[i][j] = 0.0f;
    // M02: float4 global loads (16B-aligned when K%4==0 and N%4==0); the
    // +1-padded smem rows break 16B store alignment, so each float4 lands as
    // four scalar smem stores — the win is the single global transaction.
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    for (int m0 = 0; m0 < rows; m0 += MBK) {
        // stage A^T: As[m][k] = X[s + m0 + m][k0 + k] — m is the REDUCTION index
        if (vec_ok) {
            const float4* x4 = (const float4*)X;
            const int k4n = MBK / 4;
            for (int idx = tid; idx < MBM * k4n; idx += nth) {
                int k4 = idx % (MBM / 4), m = idx / (MBM / 4);
                int gm = s + m0 + m, gk = k0 + k4 * 4;
                bool in = (m0 + m < rows) && (gk + 4 <= K);
                float4 v = in ? x4[(size_t)gm * (K / 4) + (gk / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                As[m][k4 * 4 + 0] = v.x;
                As[m][k4 * 4 + 1] = v.y;
                As[m][k4 * 4 + 2] = v.z;
                As[m][k4 * 4 + 3] = v.w;
            }
            // stage B: Bs[m][n] = dY[s + m0 + m][n0 + n]
            const float4* d4 = (const float4*)dY;
            for (int idx = tid; idx < (MBN / 4) * MBK; idx += nth) {
                int n4 = idx % (MBN / 4), m = idx / (MBN / 4);
                int gn = n0 + n4 * 4, gm = s + m0 + m;
                bool in = (m0 + m < rows) && (gn + 4 <= N);
                float4 v = in ? d4[(size_t)gm * (N / 4) + (gn / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                Bs[m][n4 * 4 + 0] = v.x;
                Bs[m][n4 * 4 + 1] = v.y;
                Bs[m][n4 * 4 + 2] = v.z;
                Bs[m][n4 * 4 + 3] = v.w;
            }
        } else {
        for (int idx = tid; idx < MBM * MBK; idx += nth) {
            int k = idx % MBM, m = idx / MBM;
            int gm = s + m0 + m, gk = k0 + k;
            As[m][k] = (m0 + m < rows && gk < K) ? X[(size_t)gm * K + gk] : 0.0f;
        }
        for (int idx = tid; idx < MBN * MBK; idx += nth) {
            int n = idx % MBN, m = idx / MBN;
            int gn = n0 + n, gm = s + m0 + m;
            Bs[m][n] = (m0 + m < rows && gn < N) ? dY[(size_t)gm * N + gn] : 0.0f;
        }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < MBK; kk++) {
            float ar[MRT], br[MRT];
            #pragma unroll
            for (int i = 0; i < MRT; i++) ar[i] = As[kk][ty * MRT + i];
            #pragma unroll
            for (int j = 0; j < MRT; j++) br[j] = Bs[kk][tx * MRT + j];
            #pragma unroll
            for (int i = 0; i < MRT; i++)
                #pragma unroll
                for (int j = 0; j < MRT; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    // write dW[g] tile
    float* base = dW + (size_t)g * K * N;
    #pragma unroll
    for (int i = 0; i < MRT; i++) {
        int gk = k0 + ty * MRT + i;
        if (gk >= K) continue;
        #pragma unroll
        for (int j = 0; j < MRT; j++) {
            int gn = n0 + tx * MRT + j;
            if (gn < N) base[(size_t)gk * N + gn] = acc[i][j];
        }
    }
}

// zero-fill dW for empty groups (also the "every element written" guarantee when a
// group is empty; non-empty tiles are overwritten by the GEMM kernel)
__global__ void moe_zero_kernel(float* __restrict__ dW, size_t total) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < total; i += stride) dW[i] = 0.0f;
}

// X, dY, group_offsets, dW are device pointers
extern "C" void solve(const float* X, const float* dY, const int* group_offsets, float* dW, int G,
                      int M_total, int K, int N) {
    size_t total = (size_t)G * K * N;
    // zero everything first (handles empty groups + uninitialized buffer), then the
    // GEMM tiles overwrite non-empty groups' tiles
    moe_zero_kernel<<<(total + 255) / 256, 256>>>(dW, total);
    dim3 block(16, 16);
    dim3 grid((N + MBN - 1) / MBN, (K + MBM - 1) / MBM, G);
    moe_dW_kernel<<<grid, block>>>(X, dY, group_offsets, dW, G, K, N);
    cudaDeviceSynchronize();
}
