// GPT-2 transformer decoder block (LeetGPU #74, hard): pre-norm block for the
// 124M architecture — d_model=768, 12 heads (d_k=64), ffn=3072, seq up to 4096.
// Pipeline: x' = x + MHA(LN1(x));  out = x' + FFN(LN2(x')) with GELU-tanh FFN.
// Perf shape seq_len=1024: 4 GEMMs (QKV 1024x768x2304, attn-proj 1024x768x768,
// fc 1024x768x3072, proj 1024x3072x768 = 13.2 GFLOP total) + non-causal
// 12-head attention (1.6 GFLOP scores + 1.6 GFLOP PV).
//
// Design: five kernel families, all proven house patterns —
//   1. ln_kernel: block-per-row LayerNorm (double stats over smem-staged row,
//      gamma+beta applied on write).
//   2. gemm_kernel: the regblock (64x64 tile, 16x16 threads, 4x4 register
//      micro-tile) with an optional bias epilogue flag.
//   3. gemm_gelu_kernel: same regblock with GELU-tanh fused into the epilogue
//      (fc pass: GELU(z·W_fc + b_fc)).
//   4. mha_flash_kernel: the #12 flash-attention kernel (warp-per-row,
//      lane-per-key online softmax, float4 I/O), instantiated per head via
//      head_off + d_model row stride, no causal mask, scale = 1/sqrt(64).
//   5. add_kernel: residual adds.
// Weight packing offsets are statement-fixed; the packed buffer is indexed
// directly (no unpacking pass — pointers alias into `weights`).
#include <cuda_runtime.h>
#include <math_constants.h>

// weight buffer offsets (floats)
#define W_G1 0
#define W_B1 768
#define W_WQKV 1536
#define W_BQKV 1771008
#define W_WATTN 1773312
#define W_BATTN 2363136
#define W_G2 2363904
#define W_B2 2364672
#define W_WFC 2365440
#define W_BFC 4724736
#define W_WPROJ 4727808
#define W_BPROJ 7087104

// ---------------- LayerNorm: one block per row ----------------
__global__ void __launch_bounds__(256)
gpt2_ln_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
               const float* __restrict__ beta, float* __restrict__ y,
               int T, int C) {
    extern __shared__ float s_row[];
    int row = blockIdx.x;
    if (row >= T) return;
    const float* xr = x + (size_t)row * C;
    int tid = threadIdx.x;
    for (int j = tid; j < C; j += blockDim.x) s_row[j] = xr[j];
    __syncthreads();
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    double part = 0.0;
    for (int j = tid; j < C; j += blockDim.x) part += (double)s_row[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, (double)part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = t / (double)C;
    }
    __syncthreads();
    double mean = s_red[0];
    double part2 = 0.0;
    for (int j = tid; j < C; j += blockDim.x) {
        double d = (double)s_row[j] - mean;
        part2 += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part2 += __shfl_xor_sync(0xffffffffu, (double)part2, off);
    if (lane == 0) s_red[warp] = part2;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = 1.0 / sqrt(t / (double)C + 1e-5);
    }
    __syncthreads();
    float rstd = (float)s_red[0];
    for (int j = tid; j < C; j += blockDim.x)
        y[(size_t)row * C + j] = (float)(((double)s_row[j] - mean) * rstd) * gamma[j] + beta[j];
}

// ---------------- regblock GEMM with bias epilogue ----------------
#define GB 64
#define GN 64
#define GK 16
#define GR 4

__global__ void __launch_bounds__(256)
gpt2_gemm_kernel(const float* __restrict__ A, const float* __restrict__ B,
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
            Bs[k][n] = (gn < N && gk < K) ? B[(size_t)gk * N + gn] : 0.0f;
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
            if (gn < N)
                C[(size_t)gm * N + gn] = acc[i][j] + bias[gn];
        }
    }
}

// fc pass: GEMM with bias + GELU-tanh epilogue
__global__ void __launch_bounds__(256)
gpt2_gemm_gelu_kernel(const float* __restrict__ A, const float* __restrict__ B,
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
            Bs[k][n] = (gn < N && gk < K) ? B[(size_t)gk * N + gn] : 0.0f;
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
    // GELU tanh approximation
    #pragma unroll
    for (int i = 0; i < GR; i++) {
        int gm = row0 + ty * GR + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < GR; j++) {
            int gn = col0 + tx * GR + j;
            if (gn < N) {
                float h = acc[i][j] + bias[gn];
                C[(size_t)gm * N + gn] =
                    0.5f * h * (1.0f + tanhf(0.7978845608028654f * (h + 0.044715f * h * h * h)));
            }
        }
    }
}

// ---------------- flash attention (per head, non-causal) ----------------
#define AT_WARPS 4
#define AT_ROWS 4
#define AT_KV 32

__global__ void __launch_bounds__(128)
gpt2_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, float* __restrict__ O,
                 int T, int d_model, int o_stride, int dk, int head_off, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * AT_ROWS + warp;
    const bool row_ok = (m < T);
    const int d4 = dk >> 2;
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + AT_KV * dk;

    float m_run = -INFINITY, L_run = 0.0f;
    float acc[64];
    #pragma unroll
    for (int i = 0; i < 64; i++) acc[i] = 0.0f;
    const float* qrow = Q + (size_t)m * d_model + head_off;

    for (int n0 = 0; row_ok && n0 < T; n0 += AT_KV) {
        for (int idx = threadIdx.x; idx < AT_KV * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] = ((const float4*)(K + (size_t)(n0 + r) * d_model + head_off))[c4];
            ((float4*)sV)[r * d4 + c4] = ((const float4*)(V + (size_t)(n0 + r) * d_model + head_off))[c4];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (k_idx < T) {
            const float4* k4 = (const float4*)(sK + lane * dk);
            const float4* v4 = (const float4*)(sV + lane * dk);
            float part = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; c++) {   // d4 = 16 for dk=64
                float4 qv = ((const float4*)qrow)[c];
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
    // warp butterfly merge of (m, L, acc)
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
    if (base < dk) {
        float4 o = make_float4(acc[base+0] * invL, acc[base+1] * invL,
                               acc[base+2] * invL, acc[base+3] * invL);
        ((float4*)(O + (size_t)m * o_stride + head_off))[base >> 2] = o;
    }
}

// ---------------- residual add ----------------
__global__ void gpt2_add_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// ROUND-27: cached scratch pool for the seven intermediate buffers (see
// gpt2_cuda_core_solve). Private-stream cudaMallocAsync, grow-only.
static void* g_gpt2_pool = nullptr;
static size_t g_gpt2_pool_cap = 0;
static cudaStream_t g_gpt2_stream = nullptr;

// x, weights, output are device pointers.
// attn_hook != NULL replaces the 12-launch CUDA-core flash (step 3) with the
// caller's tensor path for its gated shapes (the hook owns the whole
// (qkv, attn) attention stage; everything else is unchanged).
static void gpt2_cuda_core_solve(const float* x, const float* weights,
                                 float* output, int seq_len,
                                 void (*attn_hook)(const float*, float*, int, float)) {
    const int T = seq_len, C = 768, DK = 64, F = 3072;
    const size_t Ts = (size_t)T;
    // ROUND-27: the seven per-call cudaMalloc/cudaFree (37.7 MB of scratch at
    // the perf shape T=1024: ffn 12.6 MB, qkv 9.4 MB, xhat/attn/x1/xhat2/proj
    // 3.15 MB each) are carved out of ONE cached grow-only pool on a private
    // stream (the round-26 pattern). 256-B-aligned offsets.
    auto align = [](size_t v) { return (v + 255) & ~(size_t)255; };
    size_t o_xhat  = 0;
    size_t o_qkv   = align(o_xhat  + Ts * C * 4);
    size_t o_attn  = align(o_qkv   + Ts * 2304 * 4);
    size_t o_x1    = align(o_attn  + Ts * C * 4);
    size_t o_xhat2 = align(o_x1    + Ts * C * 4);
    size_t o_ffn   = align(o_xhat2 + Ts * C * 4);
    size_t o_proj  = align(o_ffn   + Ts * F * 4);
    size_t need    = align(o_proj  + Ts * C * 4) + 256;
    if (g_gpt2_pool_cap < need) {
        if (!g_gpt2_stream) cudaStreamCreate(&g_gpt2_stream);
        if (g_gpt2_pool) {
            cudaFreeAsync(g_gpt2_pool, g_gpt2_stream);
            cudaStreamSynchronize(g_gpt2_stream);
        }
        cudaMallocAsync((void**)&g_gpt2_pool, need, g_gpt2_stream);
        g_gpt2_pool_cap = need;
    }
    char* base = (char*)g_gpt2_pool;
    float *xhat  = (float*)(base + o_xhat);
    float *qkv   = (float*)(base + o_qkv);
    float *attn  = (float*)(base + o_attn);
    float *x1    = (float*)(base + o_x1);
    float *xhat2 = (float*)(base + o_xhat2);
    float *ffn   = (float*)(base + o_ffn);
    float *proj  = (float*)(base + o_proj);

    const float* g1 = weights + W_G1;
    const float* b1 = weights + W_B1;
    const float* wqkv = weights + W_WQKV;
    const float* bqkv = weights + W_BQKV;
    const float* wattn = weights + W_WATTN;
    const float* battn = weights + W_BATTN;
    const float* g2 = weights + W_G2;
    const float* b2 = weights + W_B2;
    const float* wfc = weights + W_WFC;
    const float* bfc = weights + W_BFC;
    const float* wproj = weights + W_WPROJ;
    const float* bproj = weights + W_BPROJ;

    dim3 tblk(16, 16);
    int n = T * C;

    // 1. LN1 -> xhat
    gpt2_ln_kernel<<<T, 256, C * 4>>>(x, g1, b1, xhat, T, C);
    // 2. QKV GEMM
    gpt2_gemm_kernel<<<dim3((2304 + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        xhat, wqkv, bqkv, qkv, T, C, 2304);
    // 3. 12-head non-causal attention (Q/K/V are column slices of qkv)
    {
        float scale = 0.125f;   // 1/sqrt(64)
        if (attn_hook) {
            attn_hook(qkv, attn, T, scale);
        } else {
            int smem = 2 * AT_KV * DK * 4;
            for (int h = 0; h < 12; h++)
                gpt2_attn_kernel<<<(T + AT_ROWS - 1) / AT_ROWS, 128, smem>>>(
                    qkv, qkv + C, qkv + 2 * C, attn, T, 2304, C, DK, h * DK, scale);
        }
    }
    // 4. attention output projection
    gpt2_gemm_kernel<<<dim3((C + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        attn, wattn, battn, proj, T, C, C);
    // 5. residual: x1 = x + proj
    gpt2_add_kernel<<<(n + 255) / 256, 256>>>(x, proj, x1, n);
    // 6. LN2 -> xhat2
    gpt2_ln_kernel<<<T, 256, C * 4>>>(x1, g2, b2, xhat2, T, C);
    // 7. fc GEMM + GELU
    gpt2_gemm_gelu_kernel<<<dim3((F + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        xhat2, wfc, bfc, ffn, T, C, F);
    // 8. proj GEMM
    gpt2_gemm_kernel<<<dim3((C + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        ffn, wproj, bproj, proj, T, F, C);
    // 9. residual: output = x1 + proj
    gpt2_add_kernel<<<(n + 255) / 256, 256>>>(x1, proj, output, n);
    cudaDeviceSynchronize();
    // the pool is cached; nothing to free per call
}
