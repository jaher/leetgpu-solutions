// DiT block (LeetGPU #116, hard): adaLN-Zero diffusion transformer block.
// Per sample: six modulation vectors from SiLU(c)·W_ada^T + b_ada (each a 512-
// slice of the 3072-wide output, order: gamma_msa|alpha_msa|g_msa|gamma_mlp|
// alpha_mlp|g_mlp), broadcast over the sample's seq_len tokens:
//   h  = LN(x)·(1+alpha_msa) + gamma_msa      (LN eps 1e-6, NO affine)
//   x' = x + g_msa ⊙ Attn(h)                  (8 heads, dk=64, non-causal)
//   h' = LN(x')·(1+alpha_mlp) + gamma_mlp
//   out= x' + g_mlp ⊙ GELU(h'·W_fc1^T+b_fc1)·W_fc2^T+b_fc2
// Weights (out_dim, in_dim) row-major — the A·Bᵀ regblock form. Tokens never
// mix across samples. Perf shape B=4, T=1024 (~34 GFLOP).
//
// Design: the llama/gpt2-block kernel set with an adaLN prologue —
//   la_adaln_kernel: per-sample modulation GEMV (grid B, one block computes
//     all 3072 outputs via thread-strided dots over 512, SiLU applied to c
//     inline).
//   la_lnmod_kernel: block per token — LN (double stats, eps 1e-6, no
//     affine) then scale by (1+alpha[sample]) and shift by gamma[sample];
//     the sample index is token / seq_len.
//   la_gemm_tb_kernel: the A·Bᵀ regblock (weights (out,in)).
//   la_gemm_gelu_kernel: regblock + GELU-tanh epilogue (fc1).
//   la_attn_kernel: the #74 flash kernel, instantiated per (batch, head) —
//     non-causal, head geometry from the packed QKV (B,T,8,64) layout:
//     row stride 1536, head offset b·T·1536 + h·64.
//   la_scaleadd_kernel: residual + gate ⊙ branch (x + g⊙y elementwise with
//     per-sample g broadcast).
#include <cuda_runtime.h>
#include <math_constants.h>

#define D_WADA 0
#define D_BADA 1572864
#define D_WQKV 1575936
#define D_BQKV 2362368
#define D_WO 2363904
#define D_BO 2626048
#define D_WFC1 2626560
#define D_BFC1 3675136
#define D_WFC2 3677184
#define D_BFC2 4725760
#define D_TOTAL 4726272

__device__ __forceinline__ float dit_silu(float x) {
    return x / (1.0f + __expf(-x));
}
__device__ __forceinline__ float dit_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// ---------------- adaLN modulation: one block per sample ----------------
__global__ void __launch_bounds__(256)
dit_adaln_kernel(const float* __restrict__ c, const float* __restrict__ weights,
                 float* __restrict__ mod /* B x 3072 */) {
    int b = blockIdx.x;
    const float* cb = c + (size_t)b * 512;
    const float* W = weights + D_WADA;
    const float* ba = weights + D_BADA;
    float* mb = mod + (size_t)b * 3072;
    // each thread computes output cols strided; dot over 512 with SiLU(c)
    for (int j = threadIdx.x; j < 3072; j += blockDim.x) {
        const float* wrow = W + (size_t)j * 512;
        float acc = 0.0f;
        for (int k = 0; k < 512; k++)
            acc += dit_silu(cb[k]) * wrow[k];
        mb[j] = acc + ba[j];
    }
}

// ---------------- LN (no affine) + per-sample modulate ----------------
__global__ void __launch_bounds__(256)
dit_lnmod_kernel(const float* __restrict__ x, const float* __restrict__ mod,
                 float* __restrict__ h, int B, int T) {
    extern __shared__ float s_row[];
    int token = blockIdx.x;
    if (token >= B * T) return;
    int b = token / T;
    const float* modb = mod + (size_t)b * 3072;
    const float* alpha = modb + 512;      // alpha_msa
    const float* gamma = modb;            // gamma_msa
    const float* xr = x + (size_t)token * 512;
    int tid = threadIdx.x;
    for (int j = tid; j < 512; j += blockDim.x) s_row[j] = xr[j];
    __syncthreads();
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    double part = 0.0;
    for (int j = tid; j < 512; j += blockDim.x) part += (double)s_row[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, (double)part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = t / 512.0;
    }
    __syncthreads();
    double mean = s_red[0];
    double part2 = 0.0;
    for (int j = tid; j < 512; j += blockDim.x) {
        double dd = (double)s_row[j] - mean;
        part2 += dd * dd;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part2 += __shfl_xor_sync(0xffffffffu, (double)part2, off);
    if (lane == 0) s_red[warp] = part2;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = 1.0 / sqrt(t / 512.0 + 1e-6);
    }
    __syncthreads();
    float rstd = (float)s_red[0];
    float* hr = h + (size_t)token * 512;
    for (int j = tid; j < 512; j += blockDim.x)
        hr[j] = (float)(((double)s_row[j] - mean) * rstd) * (1.0f + alpha[j]) + gamma[j];
}

// LN + MLP-branch modulate (gamma_mlp at mod+1536, alpha_mlp at mod+2048)
__global__ void __launch_bounds__(256)
dit_lnmod2_kernel(const float* __restrict__ x, const float* __restrict__ mod,
                  float* __restrict__ h, int B, int T) {
    extern __shared__ float s_row[];
    int token = blockIdx.x;
    if (token >= B * T) return;
    int b = token / T;
    const float* modb = mod + (size_t)b * 3072;
    const float* alpha = modb + 2048;
    const float* gamma = modb + 1536;
    const float* xr = x + (size_t)token * 512;
    int tid = threadIdx.x;
    for (int j = tid; j < 512; j += blockDim.x) s_row[j] = xr[j];
    __syncthreads();
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    double part = 0.0;
    for (int j = tid; j < 512; j += blockDim.x) part += (double)s_row[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, (double)part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = t / 512.0;
    }
    __syncthreads();
    double mean = s_red[0];
    double part2 = 0.0;
    for (int j = tid; j < 512; j += blockDim.x) {
        double dd = (double)s_row[j] - mean;
        part2 += dd * dd;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part2 += __shfl_xor_sync(0xffffffffu, (double)part2, off);
    if (lane == 0) s_red[warp] = part2;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = 1.0 / sqrt(t / 512.0 + 1e-6);
    }
    __syncthreads();
    float rstd = (float)s_red[0];
    float* hr = h + (size_t)token * 512;
    for (int j = tid; j < 512; j += blockDim.x)
        hr[j] = (float)(((double)s_row[j] - mean) * rstd) * (1.0f + alpha[j]) + gamma[j];
}

// ---------------- A·Bᵀ regblock (weights (out,in) row-major) ----------------
#define GB 64
#define GN 64
#define GK 16
#define GR 4

__global__ void __launch_bounds__(256)
dit_gemm_tb_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   const float* __restrict__ bias, float* __restrict__ C,
                   int M, int K, int N) {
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

    for (int k0 = 0; k0 < K; k0 += GK) {
        for (int idx = tid; idx < GB * GK; idx += nth) {
            int m = idx % GB, k = idx / GB;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int idx = tid; idx < GN * GK; idx += nth) {
            int n = idx % GN, k = idx / GN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : 0.0f;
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
            if (gn < N) C[(size_t)gm * N + gn] = acc[i][j] + bias[gn];
        }
    }
}

// fc1: GEMM + GELU epilogue
__global__ void __launch_bounds__(256)
dit_gemm_gelu_kernel(const float* __restrict__ A, const float* __restrict__ B,
                     const float* __restrict__ bias, float* __restrict__ C,
                     int M, int K, int N) {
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

    for (int k0 = 0; k0 < K; k0 += GK) {
        for (int idx = tid; idx < GB * GK; idx += nth) {
            int m = idx % GB, k = idx / GB;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int idx = tid; idx < GN * GK; idx += nth) {
            int n = idx % GN, k = idx / GN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : 0.0f;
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
            if (gn < N) C[(size_t)gm * N + gn] = dit_gelu(acc[i][j] + bias[gn]);
        }
    }
}

// ---------------- flash attention per (batch, head), non-causal ----------------
#define AT_ROWS 4
#define AT_KV 32

__global__ void __launch_bounds__(128)
dit_attn_kernel(const float* __restrict__ QKV, float* __restrict__ O,
                int T, int b, int head, float scale) {
    // QKV layout: (B*T, 1536); Q at col 0, K at 512, V at 1024; head h cols h*64
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * AT_ROWS + warp;
    const bool row_ok = (m < T);
    const int d4 = 16;
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + AT_KV * 64;

    const int qbase = (size_t)b * T * 1536 + head * 64;
    float m_run = -INFINITY, L_run = 0.0f;
    float acc[64];
    #pragma unroll
    for (int i = 0; i < 64; i++) acc[i] = 0.0f;
    const float4* qrow = (const float4*)(QKV + qbase + (size_t)m * 1536);

    for (int n0 = 0; row_ok && n0 < T; n0 += AT_KV) {
        const int kn = min(AT_KV, T - n0);
        // staging is block-uniform in structure: all 128 threads participate
        for (int idx = threadIdx.x; idx < kn * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] = ((const float4*)(QKV + qbase + (size_t)(n0 + r) * 1536 + 512))[c4];
            ((float4*)sV)[r * d4 + c4] = ((const float4*)(QKV + qbase + (size_t)(n0 + r) * 1536 + 1024))[c4];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (k_idx < T) {
            const float4* k4 = (const float4*)(sK + lane * 64);
            const float4* v4 = (const float4*)(sV + lane * 64);
            float part = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                float4 qv = qrow[c];
                float4 kv = k4[c];
                part += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float r = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
            L_run = L_run * r + e;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                float4 vv = v4[c];
                acc[4*c+0] = acc[4*c+0] * r + e * vv.x;
                acc[4*c+1] = acc[4*c+1] * r + e * vv.y;
                acc[4*c+2] = acc[4*c+2] * r + e * vv.z;
                acc[4*c+3] = acc[4*c+3] * r + e * vv.w;
            }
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
        for (int c = 0; c < 16; c++) {
            float4 vo;
            vo.x = __shfl_xor_sync(0xffffffffu, acc[4*c+0], off);
            vo.y = __shfl_xor_sync(0xffffffffu, acc[4*c+1], off);
            vo.z = __shfl_xor_sync(0xffffffffu, acc[4*c+2], off);
            vo.w = __shfl_xor_sync(0xffffffffu, acc[4*c+3], off);
            acc[4*c+0] = acc[4*c+0] * f + vo.x * fo;
            acc[4*c+1] = acc[4*c+1] * f + vo.y * fo;
            acc[4*c+2] = acc[4*c+2] * f + vo.z * fo;
            acc[4*c+3] = acc[4*c+3] * f + vo.w * fo;
        }
        m_run = mn;
    }
    float invL = 1.0f / L_run;
    int base = lane * 4;
    if (base < 64) {
        // O layout: (B*T, 512), head cols head*64
        float4* orow = (float4*)(O + (size_t)b * T * 512 + head * 64 + (size_t)m * 512);
        orow[base >> 2] = make_float4(acc[base+0] * invL, acc[base+1] * invL,
                                      acc[base+2] * invL, acc[base+3] * invL);
    }
}

// ---------------- residual + per-sample gate ----------------
__global__ void __launch_bounds__(256)
dit_scaleadd_kernel(const float* __restrict__ x, const float* __restrict__ y,
                    const float* __restrict__ g /* B x 3072 slice base */,
                    float* __restrict__ out, int B, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)B * T * 512;
    if (i >= n) return;
    int b = (int)(i / ((long long)T * 512));
    // mod rows are 3072 wide; the caller passes the slice base (mod + slice_off)
    // and the gate for sample b sits at g[b*3072 + col]
    out[i] = x[i] + g[(size_t)b * 3072 + (i % 512)] * y[i];
}

// fused grid.z = (B*H) variant: one launch for all batch/head pairs
// (round-6 sweep winner over 32 serialized launches)
__global__ void __launch_bounds__(128)
dit_attn_kernel_bh(const float* __restrict__ QKV, float* __restrict__ O,
                   int T, int B, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * AT_ROWS + warp;
    const bool row_ok = (m < T);
    const int d4 = 16;
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + AT_KV * 64;
    const int b = blockIdx.z / 8;
    const int head = blockIdx.z % 8;
    const int qbase = (size_t)b * T * 1536 + head * 64;
    float m_run = -INFINITY, L_run = 0.0f;
    float acc[64];
    #pragma unroll
    for (int i = 0; i < 64; i++) acc[i] = 0.0f;
    for (int n0 = 0; row_ok && n0 < T; n0 += AT_KV) {
        const int kn = min(AT_KV, T - n0);
        for (int idx = threadIdx.x; idx < kn * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] =
                ((const float4*)(QKV + (size_t)(b * T + n0 + r) * 1536 + 512 + head * 64))[c4];
            ((float4*)sV)[r * d4 + c4] =
                ((const float4*)(QKV + (size_t)(b * T + n0 + r) * 1536 + 1024 + head * 64))[c4];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (k_idx < T) {
            const float4* k4 = (const float4*)(sK + lane * 64);
            const float4* v4 = (const float4*)(sV + lane * 64);
            const float4* q4 = (const float4*)(QKV + (size_t)(b * T + m) * 1536 + head * 64);
            float part = 0.0f;
            for (int c = 0; c < d4; c++) {
                float4 qv = q4[c];
                float4 kv = k4[c];
                part += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float rs = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
            L_run = L_run * rs + e;
            for (int c = 0; c < d4; c++) {
                float4 vv = v4[c];
                acc[4*c+0] = acc[4*c+0] * rs + e * vv.x;
                acc[4*c+1] = acc[4*c+1] * rs + e * vv.y;
                acc[4*c+2] = acc[4*c+2] * rs + e * vv.z;
                acc[4*c+3] = acc[4*c+3] * rs + e * vv.w;
            }
            m_run = mn;
        }
        __syncthreads();
    }
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, m_run, off);
        float Lo = __shfl_down_sync(0xffffffffu, L_run, off);
        float mn = fmaxf(m_run, mo);
        float rs = (mn == -INFINITY) ? 0.0f : __expf(m_run - mn);
        float rso = (mn == -INFINITY) ? 0.0f : __expf(mo - mn);
        L_run = L_run * rs + Lo * rso;
        for (int c = 0; c < d4; c++) {
            float a0 = acc[4*c+0], a1 = acc[4*c+1], a2 = acc[4*c+2], a3 = acc[4*c+3];
            float b0 = __shfl_down_sync(0xffffffffu, a0, off);
            float b1 = __shfl_down_sync(0xffffffffu, a1, off);
            float b2 = __shfl_down_sync(0xffffffffu, a2, off);
            float b3 = __shfl_down_sync(0xffffffffu, a3, off);
            acc[4*c+0] = a0 * rs + b0 * rso;
            acc[4*c+1] = a1 * rs + b1 * rso;
            acc[4*c+2] = a2 * rs + b2 * rso;
            acc[4*c+3] = a3 * rs + b3 * rso;
        }
        m_run = mn;
    }
    if (lane == 0 && row_ok) {
        float invL = 1.0f / L_run;
        float* o = O + (size_t)(b * T + m) * 512 + head * 64;
        for (int c = 0; c < d4; c++)
            ((float4*)o)[c] = make_float4(acc[4*c+0] * invL, acc[4*c+1] * invL,
                                          acc[4*c+2] * invL, acc[4*c+3] * invL);
    }
}

// ROUND-27: cached scratch pool for the eight intermediate buffers (see
// dit_cuda_core_solve). Private-stream cudaMallocAsync, grow-only.
static void* g_dit_pool = nullptr;
static size_t g_dit_pool_cap = 0;
static cudaStream_t g_dit_stream = nullptr;

// x, c, weights, output are device pointers.
// CUDA-core entry point (renamed from solve by round 18 so the GB10
// solution_sm121.cu can layer the tensor flash on top and delegate the rest).
// attn_hook != NULL replaces step 4's fused-launch flash with the caller's
// tensor path (the hook owns the (qkv, attn) stage for its gated shapes).
static void dit_cuda_core_solve(const float* x, const float* c, const float* weights,
                               float* output, int batch_size, int seq_len,
                               void (*attn_hook)(const float*, float*, int, int, float)) {
    const int B = batch_size, T = seq_len, C = 512;
    long long n = (long long)B * T * C;
    // ROUND-27: the eight per-call cudaMalloc/cudaFree (100.7 MB of scratch at
    // the perf shape B=4 T=1024: ffn 33.6 MB, qkv 25.2 MB, h/x1/h2/attn/proj
    // 8.4 MB each, mod 0.05 MB) are carved out of ONE cached grow-only pool on
    // a private stream (the round-26 pattern). Offsets are 256-B aligned so the
    // float4 loads inside the GEMM kernels stay legal.
    auto align = [](size_t v) { return (v + 255) & ~(size_t)255; };
    size_t off_mod  = 0;
    size_t off_h    = align(off_mod  + (size_t)B * 3072 * 4);
    size_t off_x1   = align(off_h    + (size_t)n * 4);
    size_t off_h2   = align(off_x1   + (size_t)n * 4);
    size_t off_qkv  = align(off_h2   + (size_t)n * 4);
    size_t off_attn = align(off_qkv  + (size_t)n * 3 * 4);
    size_t off_proj = align(off_attn + (size_t)n * 4);
    size_t off_ffn  = align(off_proj + (size_t)n * 4);
    size_t need     = align(off_ffn  + (size_t)B * T * 2048 * 4) + 256;
    if (g_dit_pool_cap < need) {
        if (!g_dit_stream) cudaStreamCreate(&g_dit_stream);
        if (g_dit_pool) {
            cudaFreeAsync(g_dit_pool, g_dit_stream);
            cudaStreamSynchronize(g_dit_stream);
        }
        cudaMallocAsync((void**)&g_dit_pool, need, g_dit_stream);
        g_dit_pool_cap = need;
    }
    char* base = (char*)g_dit_pool;
    float *mod  = (float*)(base + off_mod);
    float *h    = (float*)(base + off_h);
    float *x1   = (float*)(base + off_x1);
    float *h2   = (float*)(base + off_h2);
    float *qkv  = (float*)(base + off_qkv);
    float *attn = (float*)(base + off_attn);
    float *proj = (float*)(base + off_proj);
    float *ffn  = (float*)(base + off_ffn);
    dim3 tblk(16, 16);

    // 1. adaLN modulation
    dit_adaln_kernel<<<B, 256>>>(c, weights, mod);
    // 2. LN + msa modulate
    dit_lnmod_kernel<<<(int)(B * T), 256, C * 4>>>(x, mod, h, B, T);
    // 3. QKV GEMM (B*T, 512)·(512, 1536)
    dit_gemm_tb_kernel<<<dim3(1536 / GN, (B * T + GB - 1) / GB), tblk>>>(
        h, weights + D_WQKV, weights + D_BQKV, qkv, B * T, C, 1536);
    // 4. attention — one fused launch over all (batch, head) pairs, or the
    // caller's tensor hook when it accepts this shape
    {
        float scale = 0.125f;
        if (attn_hook) {
            attn_hook(qkv, attn, B, T, scale);
        } else {
            int smem = 2 * AT_KV * 64 * 4;
            dim3 agrid((T + AT_ROWS - 1) / AT_ROWS, 1, B * 8);
            dit_attn_kernel_bh<<<agrid, 128, smem>>>(qkv, attn, T, B, scale);
        }
    }
    // 5. output projection
    dit_gemm_tb_kernel<<<dim3(C / GN, (B * T + GB - 1) / GB), tblk>>>(
        attn, weights + D_WO, weights + D_BO, proj, B * T, C, C);
    // 6. x1 = x + g_msa ⊙ proj
    dit_scaleadd_kernel<<<(unsigned int)((n + 255) / 256), 256>>>(
        x, proj, mod + 1024, x1, B, T);
    // 7. LN + mlp modulate (alpha_mlp at mod+2048, gamma_mlp at mod+1536)
    {
        // reuse lnmod with shifted mod pointers via a dedicated kernel call:
        // pass mod+1536 as the base of a 1024-wide slice? The kernel expects
        // gamma at [0], alpha at [512] of the slice base.
        dit_lnmod2_kernel<<<(int)(B * T), 256, C * 4>>>(x1, mod, h2, B, T);
    }
    // 8. fc1 + GELU
    dit_gemm_gelu_kernel<<<dim3(2048 / GN, (B * T + GB - 1) / GB), tblk>>>(
        h2, weights + D_WFC1, weights + D_BFC1, ffn, B * T, C, 2048);
    // 9. fc2
    dit_gemm_tb_kernel<<<dim3(C / GN, (B * T + GB - 1) / GB), tblk>>>(
        ffn, weights + D_WFC2, weights + D_BFC2, proj, B * T, 2048, C);
    // 10. out = x1 + g_mlp ⊙ proj (g_mlp at mod+2560)
    dit_scaleadd_kernel<<<(unsigned int)((n + 255) / 256), 256>>>(
        x1, proj, mod + 2560, output, B, T);
    cudaDeviceSynchronize();
    // the pool is cached; nothing to free per call
}
