// Gated attention (LeetGPU #147, hard, Qiu et al. 2025): causal multi-head
// SDPA where each head's output is element-wise multiplied by a sigmoid gate
// computed from the layer input: G = X·W_g (M x d_model), head j's gate is
// the column block [j·dk, (j+1)·dk) of G. The gate GEMM (2 GFLOP at perf
// shape) is a separate regblock; the sigmoid multiplies into the attention
// output write (no extra pass).
// Perf shape M=4096, d_model=512, h=8 (dk=64): attention 8.6 GFLOP causal +
// G GEMM 2.1 GFLOP.
//
// Design: three stages —
//   1. gate GEMM: plain A·B regblock (M, 512)·(512, 512) -> G.
//   2. causal flash per head (the #53 kernel: one row per warp, 8 warps per
//      block, block-uniform causal staging, templated accumulator), with the
//      gate fused into the output write: O[m][head_off + c] = head[c] ·
//      sigmoid(G[m·d_model + head_off + c]).
//   3. (fused into 2 — no third pass.)
#include <cuda_runtime.h>
#include <math_constants.h>

#define GB 64
#define GN 64
#define GK 16
#define GR 4

// gate GEMM: G = X·W_g (plain A·B, no bias)
__global__ void __launch_bounds__(256)
ga_gate_kernel(const float* __restrict__ X, const float* __restrict__ Wg,
               float* __restrict__ G, int M, int C) {
    __shared__ float As[GK][GB + 1];
    __shared__ float Bs[GK][GN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = tx + ty * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * GB;
    const int col0 = blockIdx.x * GN;
    float acc[GR][GR];
    #pragma unroll
    for (int i = 0; i < GR; i++)
        #pragma unroll
        for (int j = 0; j < GR; j++) acc[i][j] = 0.0f;

    // M02: float4 staging when 16B-aligned (C%4==0 covers both X rows and
    // Wg rows); k-fast per thread so consecutive lanes read consecutive floats.
    const bool vec_ok = ((C & 3) == 0);
    for (int k0 = 0; k0 < C; k0 += GK) {
        if (vec_ok) {
            const float4* x4 = (const float4*)X;
            const int gk4 = GK / 4;
            for (int idx = tid; idx < GB * gk4; idx += nth) {
                int m = idx % GB, k4 = idx / GB;
                int gm = row0 + m, gk = k0 + k4 * 4;
                bool in = (gm < M) && (gk + 4 <= C);
                float4 v = in ? x4[(size_t)gm * (C / 4) + (gk / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                As[k4 * 4 + 0][m] = v.x;
                As[k4 * 4 + 1][m] = v.y;
                As[k4 * 4 + 2][m] = v.z;
                As[k4 * 4 + 3][m] = v.w;
            }
            for (int idx = tid; idx < GN * GK; idx += nth) {
                int n = idx % GN, k = idx / GN;
                int gn = col0 + n, gk = k0 + k;
                Bs[k][n] = (gn < C && gk < C) ? Wg[(size_t)gk * C + gn] : 0.0f;
            }
        } else {
        for (int idx = tid; idx < GB * GK; idx += nth) {
            int m = idx % GB, k = idx / GB;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < C) ? X[(size_t)gm * C + gk] : 0.0f;
        }
        for (int idx = tid; idx < GN * GK; idx += nth) {
            int n = idx % GN, k = idx / GN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < C && gk < C) ? Wg[(size_t)gk * C + gn] : 0.0f;
        }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < GK; kk++) {
            float ar[GR], br[GR];
            #pragma unroll
            for (int i = 0; i < GR; i++) ar[i] = As[kk][ty * GR + i];
            #pragma unroll
            for (int j = 0; j < GR; j++) br[j] = Bs[kk][tx * GR + j];
            #pragma unroll
            for (int i = 0; i < GR; i++)
                #pragma unroll
                for (int j = 0; j < GR; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < GR; i++) {
        int gm = row0 + ty * GR + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < GR; j++) {
            int gn = col0 + tx * GR + j;
            if (gn < C) G[(size_t)gm * C + gn] = acc[i][j];
        }
    }
}

// causal flash with gate epilogue: one row per warp, 8 warps per block
#define GA_WARPS 8
#define GA_KV 32

template <int DV>
__global__ void __launch_bounds__(256)
ga_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
               const float* __restrict__ V, const float* __restrict__ G,
               float* __restrict__ O, int M, int d_model, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + GA_KV * DV;
    const int dk = DV;
    const int head = blockIdx.y;
    const int head_off = head * dk;

    const int m = blockIdx.x * GA_WARPS + warp;
    const bool row_ok = (m < M);
    const int m_hi = min(M - 1, (int)((blockIdx.x + 1) * GA_WARPS) - 1);
    const float* qrow = Q + (size_t)m * d_model + head_off;

    float m_run = -INFINITY, L_run = 0.0f;
    float acc[DV];
    #pragma unroll
    for (int i = 0; i < DV; i++) acc[i] = 0.0f;

    for (int n0 = 0; n0 <= m_hi; n0 += GA_KV) {
        const int kn = min(GA_KV, m_hi - n0 + 1);
        // block-uniform staging (all warps, all iterations)
        for (int idx = threadIdx.x; idx < kn * dk; idx += blockDim.x) {
            int r = idx / dk, c = idx % dk;
            sK[r * dk + c] = K[(size_t)(n0 + r) * d_model + head_off + c];
            sV[r * dk + c] = V[(size_t)(n0 + r) * d_model + head_off + c];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (row_ok && k_idx <= m) {   // causal guard
            const float* k4 = sK + lane * dk;
            const float* v4 = sV + lane * dk;
            float part = 0.0f;
            #pragma unroll
            for (int c = 0; c < DV; c++) part += qrow[c] * k4[c];
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float r = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
            L_run = L_run * r + e;
            #pragma unroll
            for (int c = 0; c < DV; c++)
                acc[c] = acc[c] * r + e * v4[c];
            m_run = mn;
        }
        __syncthreads();
    }
    if (!row_ok) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_xor_sync(0xffffffffu, m_run, off);
        float mn = fmaxf(m_run, mo);
        float f  = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
        float fo = (mo == -INFINITY) ? 0.0f : __expf(mo - mn);
        L_run = L_run * f + __shfl_xor_sync(0xffffffffu, L_run, off) * fo;
        #pragma unroll
        for (int c = 0; c < DV; c++) {
            float vo = __shfl_xor_sync(0xffffffffu, acc[c], off);
            acc[c] = acc[c] * f + vo * fo;
        }
        m_run = mn;
    }
    float invL = 1.0f / L_run;
    // gate fused into the output write: G column block for this head
    for (int c = lane; c < DV; c += 32) {
        float gate = G[(size_t)m * d_model + head_off + c];
        O[(size_t)m * d_model + head_off + c] = acc[c] * invL / (1.0f + __expf(-gate));
    }
}

// Q, K, V, X, W_g, output are device pointers.
// CUDA-core fallback entry point (renamed from solve by round 18 so the GB10
// solution_sm121.cu can layer the tensor path on top and delegate the rest;
// the sm_90/sm_100 per-arch files keep calling this directly).
static void ga_cuda_core_solve(const float* Q, const float* K, const float* V,
                               const float* X, const float* W_g, float* output,
                               int M, int d_model, int h) {
    int dk = d_model / h;
    float scale = 1.0f / sqrtf((float)dk);
    float* G;
    cudaMalloc(&G, (size_t)M * d_model * 4);
    dim3 tblk(16, 16);
    ga_gate_kernel<<<dim3((d_model + GN - 1) / GN, (M + GB - 1) / GB), tblk>>>(
        X, W_g, G, M, d_model);
    dim3 agrid((M + GA_WARPS - 1) / GA_WARPS, h);
    int smem = 2 * GA_KV * dk * 4;
    if (smem > 48 * 1024)
        cudaFuncSetAttribute(ga_attn_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    switch (dk) {
        case 1: ga_attn_kernel<1><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
        case 2: ga_attn_kernel<2><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
        case 4: ga_attn_kernel<4><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
        case 8: ga_attn_kernel<8><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
        case 16: ga_attn_kernel<16><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
        case 32: ga_attn_kernel<32><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
        case 64: ga_attn_kernel<64><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
        default: ga_attn_kernel<128><<<agrid, 256, smem>>>(Q, K, V, G, output, M, d_model, scale); break;
    }
    cudaDeviceSynchronize();
    cudaFree(G);
}
