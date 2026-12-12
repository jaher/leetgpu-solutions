// Llama-style transformer decoder block (LeetGPU #93, hard): pre-norm block with
// RMSNorm (no bias), GQA (8 query heads, 2 KV heads), RoPE on Q/K, CAUSAL
// attention, and a SwiGLU FFN. d_model=512, head_dim=64, ffn_hidden=1408, seq
// up to 4096 (perf shape 2048). No biases anywhere.
// Pipeline: x' = x + Attn(RMSNorm1(x), cos, sin);  out = x' + FFN(RMSNorm2(x')).
// Perf shape seq_len=2048: projections Q 2048x512x512, K/V 2048x512x128 x2,
// O 2048x512x512, gate/up 2048x512x1408 x2, down 2048x1408x512 = 9.4 GFLOP,
// plus causal attention ~8 heads x 2048^2 x 64 x 2 x 0.5 = 2.1 GFLOP.
//
// Design: the gpt2-block skeleton (#74) with three deltas —
//   1. RMSNorm replaces LayerNorm (mean-square only, eps INSIDE the sqrt sum,
//      no beta; one block per row, double stats).
//   2. RoPE: pairs (c, c+32) within each 64-wide head rotate by (cos, sin) —
//      fused into a standalone elementwise kernel over Q and K after the
//      projections (q1*cos - q2*sin | q1*sin + q2*cos).
//   3. Attention is causal with GQA: Q head h uses KV head h/4. One flash
//      kernel per Q head; keys beyond the diagonal are skipped by clamping the
//      key loop to n0 <= m (rows above the diagonal contribute nothing), and
//      the intra-tile `k_idx <= m` guard masks the tail. K/V pointers are
//      selected per head via kv_off = (h/4)*64.
#include <cuda_runtime.h>
#include <math_constants.h>

// weight offsets (floats), statement-fixed
#define L_W1 0
#define L_WQ 512
#define L_WK 262656
#define L_WV 328192
#define L_WO 393728
#define L_W2 655872
#define L_WGATE 656384
#define L_WUP 1377280
#define L_WDOWN 2098176

// ---------------- RMSNorm: one block per row ----------------
__global__ void __launch_bounds__(256)
llama_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                     float* __restrict__ y, int T, int C) {
    extern __shared__ float s_row[];
    int row = blockIdx.x;
    if (row >= T) return;
    const float* xr = x + (size_t)row * C;
    int tid = threadIdx.x;
    for (int j = tid; j < C; j += blockDim.x) s_row[j] = xr[j];
    __syncthreads();
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    double p = 0.0;
    for (int j = tid; j < C; j += blockDim.x) p += (double)s_row[j] * s_row[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        p += __shfl_xor_sync(0xffffffffu, (double)p, off);
    if (lane == 0) s_red[warp] = p;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int widx = 0; widx < (blockDim.x + 31) / 32; widx++) t += s_red[widx];
        s_red[0] = 1.0 / sqrt(t / (double)C + 1e-5);
    }
    __syncthreads();
    float rstd = (float)s_red[0];
    for (int j = tid; j < C; j += blockDim.x)
        y[(size_t)row * C + j] = (float)((double)s_row[j] * rstd) * w[j];
}

// ---------------- RoPE on Q (T,512) and K (T,128): pairs (c, c+32) ----------------
__global__ void llama_rope_kernel(float* __restrict__ qk, int T, int cols,
                                  int half, const float* __restrict__ cos,
                                  const float* __restrict__ sin) {
    // qk: (T, cols) row-major; heads are `2*half` wide — pairs (c, c+half) live
    // WITHIN each head, so head h occupies [h*2*half, (h+1)*2*half) and the pair
    // base resets per head (pairing across a head boundary is the classic RoPE bug)
    int nh = cols / (2 * half);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = T * nh * half;
    if (idx >= total_pairs) return;
    int c = idx % half;
    int t = idx / (nh * half);
    int h = (idx / half) % nh;
    float* row = qk + (size_t)t * cols + h * 2 * half;
    float a = row[c], b = row[c + half];
    float cs = cos[(size_t)t * half + c], sn = sin[(size_t)t * half + c];
    row[c] = a * cs - b * sn;
    row[c + half] = a * sn + b * cs;
}

// ---------------- regblock GEMM (no bias) ----------------
#define GB 64
#define GN 64
#define GK 16
#define GR 4

// A·B^T form: B is (N, K) row-major (out_dim, in_dim) — Llama packs weights
// transposed vs GPT-2. Bs[k][n] = B[n*K + k].
__global__ void __launch_bounds__(256)
llama_gemm_tb_kernel(const float* __restrict__ A, const float* __restrict__ B,
                     float* __restrict__ C, int M, int K, int N) {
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
            if (gn < N) C[(size_t)gm * N + gn] = acc[i][j];
        }
    }
}

// ---------------- SiGLU elementwise: gate = silu(a), out = gate * b ----------------
__global__ void llama_swiglu_kernel(const float* __restrict__ gate_in,
                                    const float* __restrict__ up_in,
                                    float* __restrict__ h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate_in[i];
        float silu = g / (1.0f + __expf(-g));
        h[i] = silu * up_in[i];
    }
}

// ---------------- causal flash attention, one Q head per launch ----------------
#define AT_WARPS 4
#define AT_ROWS 4
#define AT_KV 32

__global__ void __launch_bounds__(128)
llama_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, float* __restrict__ O,
                  int T, int q_stride, int kv_stride, int dk, int q_off,
                  int kv_off, float scale) {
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
    const float* qrow = Q + (size_t)m * q_stride + q_off;

    // causal: only key tiles with n0 <= m can contribute. The staging bound must be
    // BLOCK-wide (highest row in this block), not per-warp: every thread stages with its
    // own threadIdx.x against one shared limit — a per-warp m bound leaves rows unstaged
    // for warps whose own kn exceeds their threads' starting idx.
    const int m_hi = min(T - 1, (blockIdx.x + 1) * AT_ROWS - 1);
    for (int n0 = 0; row_ok && n0 <= m; n0 += AT_KV) {
        const int kn = min(AT_KV, m_hi - n0 + 1);   // block-wide staged rows
        for (int idx = threadIdx.x; idx < kn * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] = ((const float4*)(K + (size_t)(n0 + r) * kv_stride + kv_off))[c4];
            ((float4*)sV)[r * d4 + c4] = ((const float4*)(V + (size_t)(n0 + r) * kv_stride + kv_off))[c4];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (k_idx <= m) {   // causal guard inside the tile
            const float4* k4 = (const float4*)(sK + lane * dk);
            const float4* v4 = (const float4*)(sV + lane * dk);
            float part = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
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
        ((float4*)(O + (size_t)m * q_stride + q_off))[base >> 2] = o;
    }
}

// ---------------- residual add ----------------
__global__ void llama_add_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                 float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// ROUND-27: cached scratch pool for the eleven intermediate buffers (see
// llama_cuda_core_solve). Private-stream cudaMallocAsync, grow-only.
static void* g_llama_pool = nullptr;
static size_t g_llama_pool_cap = 0;
static cudaStream_t g_llama_stream = nullptr;

// x, weights, cos, sin, output are device pointers.
// attn_hook != NULL replaces the 8-launch CUDA-core flash (step 4) with
// the caller's tensor path (the hook owns the whole (q, k, v, attn)
// attention stage; everything else is unchanged). Round-21 factoring so
// the sm_121 file can gate its 3xTF32 tensor flash.
void llama_cuda_core_solve(const float* x, const float* weights, const float* cos,
                           const float* sin, float* output, int seq_len,
                           void (*attn_hook)(const float*, const float*, const float*,
                                             float*, int)) {
    const int T = seq_len, C = 512, DK = 64, NQ = 8, NKV = 2, F = 1408;
    const size_t Ts = (size_t)T;
    // ROUND-27: the eleven per-call cudaMalloc/cudaFree (61.9 MB of scratch at
    // the perf shape T=2048: gate/up/h 11.5 MB each, xhat/q/attn/x1/xhat2/proj
    // 4.2 MB each, k/v 1.05 MB each) are carved out of ONE cached grow-only
    // pool on a private stream (the round-26 pattern). 256-B-aligned offsets.
    auto align = [](size_t v) { return (v + 255) & ~(size_t)255; };
    size_t o_xhat  = 0;
    size_t o_q     = align(o_xhat  + Ts * C * 4);
    size_t o_k     = align(o_q     + Ts * NQ * DK * 4);
    size_t o_v     = align(o_k     + Ts * NKV * DK * 4);
    size_t o_attn  = align(o_v     + Ts * NKV * DK * 4);
    size_t o_x1    = align(o_attn  + Ts * C * 4);
    size_t o_xhat2 = align(o_x1    + Ts * C * 4);
    size_t o_gate  = align(o_xhat2 + Ts * C * 4);
    size_t o_up    = align(o_gate  + Ts * F * 4);
    size_t o_h     = align(o_up    + Ts * F * 4);
    size_t o_proj  = align(o_h     + Ts * F * 4);
    size_t need    = align(o_proj  + Ts * C * 4) + 256;
    if (g_llama_pool_cap < need) {
        if (!g_llama_stream) cudaStreamCreate(&g_llama_stream);
        if (g_llama_pool) {
            cudaFreeAsync(g_llama_pool, g_llama_stream);
            cudaStreamSynchronize(g_llama_stream);
        }
        cudaMallocAsync((void**)&g_llama_pool, need, g_llama_stream);
        g_llama_pool_cap = need;
    }
    char* base = (char*)g_llama_pool;
    float *xhat  = (float*)(base + o_xhat);
    float *q     = (float*)(base + o_q);
    float *k     = (float*)(base + o_k);
    float *v     = (float*)(base + o_v);
    float *attn  = (float*)(base + o_attn);
    float *x1    = (float*)(base + o_x1);
    float *xhat2 = (float*)(base + o_xhat2);
    float *gate  = (float*)(base + o_gate);
    float *up    = (float*)(base + o_up);
    float *h     = (float*)(base + o_h);
    float *proj  = (float*)(base + o_proj);

    const float* w1 = weights + L_W1;
    const float* wq = weights + L_WQ;     // (512, 512) row-major
    const float* wk = weights + L_WK;     // (128, 512)
    const float* wv = weights + L_WV;     // (128, 512)
    const float* wo = weights + L_WO;     // (512, 512)
    const float* w2 = weights + L_W2;
    const float* wgate = weights + L_WGATE;  // (1408, 512)
    const float* wup = weights + L_WUP;      // (1408, 512)
    const float* wdown = weights + L_WDOWN;  // (512, 1408)

    dim3 tblk(16, 16);

    // 1. RMSNorm1
    llama_rmsnorm_kernel<<<T, 256, C * 4>>>(x, w1, xhat, T, C);
    // 2. projections: weights are (out_dim, in_dim) row-major, so Q[t][o] =
    //    sum_c xhat[t][c]·W_Q[o][c] — the A·B^T regblock (llama_gemm_tb_kernel).
    llama_gemm_tb_kernel<<<dim3((NQ * DK + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        xhat, wq, q, T, C, NQ * DK);
    llama_gemm_tb_kernel<<<dim3((NKV * DK + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        xhat, wk, k, T, C, NKV * DK);
    llama_gemm_tb_kernel<<<dim3((NKV * DK + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        xhat, wv, v, T, C, NKV * DK);
    // 3. RoPE on Q and K — grid must cover T * heads * half pairs per tensor
    {
        int half = 32;
        int total_q = T * (NQ * DK / (2 * half)) * half;
        int total_k = T * (NKV * DK / (2 * half)) * half;
        llama_rope_kernel<<<(total_q + 255) / 256, 256>>>(q, T, NQ * DK, half, cos, sin);
        llama_rope_kernel<<<(total_k + 255) / 256, 256>>>(k, T, NKV * DK, half, cos, sin);
    }
    // 4. causal GQA attention: Q head h -> KV head h/4; q_stride = 512, kv_stride = 128
    {
        float scale = 0.125f;
        if (attn_hook) {
            attn_hook(q, k, v, attn, T);
        } else {
            int smem = 2 * AT_KV * DK * 4;
            for (int h = 0; h < NQ; h++)
                llama_attn_kernel<<<(T + AT_ROWS - 1) / AT_ROWS, 128, smem>>>(
                    q, k, v, attn, T, C, NKV * DK, DK, h * DK, (h / 4) * DK, scale);
        }
    }
    // 5. output projection: O = attn·W_O^T, W_O (512,512) row-major
    llama_gemm_tb_kernel<<<dim3((C + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        attn, wo, proj, T, C, C);
    // 6. residual x1 = x + proj
    llama_add_kernel<<<(int)((Ts * C + 255) / 256), 256>>>(x, proj, x1, T * C);
    // 7. RMSNorm2
    llama_rmsnorm_kernel<<<T, 256, C * 4>>>(x1, w2, xhat2, T, C);
    // 8. gate = xhat2·W_gate^T, up = xhat2·W_up^T (both (1408,512))
    llama_gemm_tb_kernel<<<dim3((F + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        xhat2, wgate, gate, T, C, F);
    llama_gemm_tb_kernel<<<dim3((F + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        xhat2, wup, up, T, C, F);
    // 9. h = silu(gate) * up
    llama_swiglu_kernel<<<(int)((Ts * F + 255) / 256), 256>>>(gate, up, h, T * F);
    // 10. down: y = h·W_down^T, W_down (512,1408)
    llama_gemm_tb_kernel<<<dim3((C + GN - 1) / GN, (T + GB - 1) / GB), tblk>>>(
        h, wdown, proj, T, F, C);
    // 11. output = x1 + proj
    llama_add_kernel<<<(int)((Ts * C + 255) / 256), 256>>>(x1, proj, output, T * C);
    cudaDeviceSynchronize();
    // the pool is cached; nothing to free per call
}
