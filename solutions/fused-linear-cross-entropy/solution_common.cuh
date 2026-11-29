// Fused linear cross-entropy (LeetGPU #129, hard): mean CE loss without materializing
// the N x V logits matrix. z = X W^T (N x D, V x D); loss = mean_i(logsumexp_i - z_i,t_i).
// Perf shape N=4096, D=1024, V=32768 — 275 GFLOP of matmul; the fusion exists so the
// 512 MB logits matrix never exists.
//
// Design: ONE regblock GEMM kernel per 64-row tile of X, looping over ALL v-tiles
// inside (the block owns its rows' entire vocabulary sweep, so the online (m, L)
// state lives in smem — no atomics, no second pass over logits):
//   - per v-tile: the regblock computes the 64x64 z-tile, then each thread folds its
//     4x4 cells' per-row local (m_c, L_c) into the block's smem running (m, L) per
//     row (warp-level merge + one smem merge per row),
//   - the block also captures z[i, target[i]] when the owning v-tile comes through,
//   - after the sweep each row emits (lse - z_target) to a partial array; a tiny
//     second kernel reduces to loss[0] in double.
#include <cuda_runtime.h>
#include <math_constants.h>

#define CE_BM 64
#define CE_BN 64
#define CE_BK 16
#define CE_RT 4

// Per-thread online (m, L) state in registers over the FULL v-loop (each thread owns
// 4 rows), folded once at the end by a 16-way smem merge per row — no cross-v-tile
// smem state, no races, target logit captured whenever its v-tile passes.
__global__ void __launch_bounds__(256)
flce_final_kernel(const float* __restrict__ X, const float* __restrict__ W,
                  const int* __restrict__ targets, float* __restrict__ partials,
                  int N, int D, int V) {
    __shared__ float As[CE_BK][CE_BM + 1];
    __shared__ float Bs[CE_BK][CE_BN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.x * CE_BM;
    // per-thread online state for its 4 rows
    float tm[CE_RT], tL[CE_RT], ttgt[CE_RT];
    int tcapt[CE_RT];
    #pragma unroll
    for (int i = 0; i < CE_RT; i++) { tm[i] = -CUDART_INF_F; tL[i] = 0.0f; ttgt[i] = 0.0f; tcapt[i] = 0; }
    float acc[CE_RT][CE_RT];
    for (int v0 = 0; v0 < V; v0 += CE_BN) {
        #pragma unroll
        for (int i = 0; i < CE_RT; i++)
            #pragma unroll
            for (int j = 0; j < CE_RT; j++) acc[i][j] = 0.0f;
        for (int k0 = 0; k0 < D; k0 += CE_BK) {
            for (int idx = tid; idx < CE_BM * CE_BK; idx += nth) {
                int m = idx % CE_BM, k = idx / CE_BM;
                int gm = row0 + m, gk = k0 + k;
                As[k][m] = (gm < N && gk < D) ? X[(size_t)gm * D + gk] : 0.0f;
            }
            for (int idx = tid; idx < CE_BN * CE_BK; idx += nth) {
                int n = idx % CE_BN, k = idx / CE_BN;
                int gn = v0 + n, gk = k0 + k;
                Bs[k][n] = (gn < V && gk < D) ? W[(size_t)gn * D + gk] : 0.0f;
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < CE_BK; kk++) {
                float ar[CE_RT], br[CE_RT];
                #pragma unroll
                for (int i = 0; i < CE_RT; i++) ar[i] = As[kk][ty * CE_RT + i];
                #pragma unroll
                for (int j = 0; j < CE_RT; j++) br[j] = Bs[kk][tx * CE_RT + j];
                #pragma unroll
                for (int i = 0; i < CE_RT; i++)
                    #pragma unroll
                    for (int j = 0; j < CE_RT; j++) acc[i][j] += ar[i] * br[j];
            }
            __syncthreads();
        }
        // fold this tile into the per-thread online state; padding columns (v >= V)
        // must read as -inf so exp() gives 0, not 1
        #pragma unroll
        for (int i = 0; i < CE_RT; i++) {
            int gm = row0 + ty * CE_RT + i;
            #pragma unroll
            for (int j = 0; j < CE_RT; j++)
                if (gm >= N || v0 + tx * CE_RT + j >= V) acc[i][j] = -CUDART_INF_F;
            float mc = -CUDART_INF_F;
            #pragma unroll
            for (int j = 0; j < CE_RT; j++) mc = fmaxf(mc, acc[i][j]);
            float Lc = 0.0f;
            if (mc != -CUDART_INF_F) {
                #pragma unroll
                for (int j = 0; j < CE_RT; j++) Lc += __expf(acc[i][j] - mc);
            }
            float mn = fmaxf(tm[i], mc);
            float f  = (tm[i] == -CUDART_INF_F) ? 0.0f : __expf(tm[i] - mn);
            float fo = (mc == -CUDART_INF_F) ? 0.0f : __expf(mc - mn);
            tL[i] = tL[i] * f + Lc * fo;
            tm[i] = mn;
            if (gm < N) {
                int tgt = targets[gm];
                #pragma unroll
                for (int j = 0; j < CE_RT; j++)
                    if (v0 + tx * CE_RT + j == tgt) { ttgt[i] = acc[i][j]; tcapt[i] = 1; }
            }
        }
    }
    // 16-way merge per row across tx (the row's thread group): stage to smem
    __shared__ float sm_buf[CE_BM][16];
    __shared__ float sL_buf[CE_BM][16];
    __shared__ float sT_buf[CE_BM][16];
    __shared__ int sC_buf[CE_BM][16];
    #pragma unroll
    for (int i = 0; i < CE_RT; i++) {
        int m_local = ty * CE_RT + i;
        sm_buf[m_local][tx] = tm[i];
        sL_buf[m_local][tx] = tL[i];
        sT_buf[m_local][tx] = ttgt[i];
        sC_buf[m_local][tx] = tcapt[i];
    }
    __syncthreads();
    // tx == 0 folds the 16 (m, L) pairs sequentially per row
    #pragma unroll
    for (int i = 0; i < CE_RT; i++) {
        if (tx != 0) continue;
        int m_local = ty * CE_RT + i;
        int gm = row0 + m_local;
        if (gm >= N) continue;
        float m_run = -CUDART_INF_F, L_run = 0.0f;
        for (int t = 0; t < 16; t++) {
            float mo = sm_buf[m_local][t], Lo = sL_buf[m_local][t];
            float mn = fmaxf(m_run, mo);
            float f  = (m_run == -CUDART_INF_F) ? 0.0f : __expf(m_run - mn);
            float fo = (mo == -CUDART_INF_F) ? 0.0f : __expf(mo - mn);
            L_run = L_run * f + Lo * fo;
            m_run = mn;
        }
        float lse = m_run + __logf(L_run);
        // exactly one of the row's 16 threads captured the target logit
        float zt = 0.0f;
        for (int t = 0; t < 16; t++)
            if (sC_buf[m_local][t]) zt = sT_buf[m_local][t];
        partials[gm] = lse - zt;
    }
}

// block reduce of the per-row partials (double)
__global__ void flce_reduce_kernel(const float* __restrict__ partials, float* __restrict__ loss,
                                   int N) {
    __shared__ double s_red[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    double p = 0.0;
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += gridDim.x * blockDim.x)
        p += (double)partials[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, (double)p, off);
    if (lane == 0) s_red[warp] = p;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        atomicAdd(loss, (float)(t / (double)N));   // loss pre-zeroed by caller
    }
}

// X, W, targets, loss are device pointers
extern "C" void solve(const float* X, const float* W, const int* targets, float* loss, int N, int D,
                      int V) {
    float* partials;
    cudaMalloc(&partials, (size_t)N * 4);
    cudaMemsetAsync(loss, 0, 4);   // loss[0] is assigned-by-accumulation; zero first
    flce_final_kernel<<<(N + CE_BM - 1) / CE_BM, dim3(16, 16)>>>(X, W, targets, partials, N, D, V);
    flce_reduce_kernel<<<(N + 255) / 256, 256>>>(partials, loss, N);
    cudaDeviceSynchronize();
    cudaFree(partials);
}
