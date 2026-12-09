// Multi-head self-attention (LeetGPU #12, hard): per head i (d_k = d_model/h),
// head_i = softmax(Q_i K_i^T / sqrt(d_k)) V_i where Q_i/K_i/V_i are column slices
// [i*d_k, (i+1)*d_k) of the N x d_model inputs, and the outputs concatenate back
// into the same columns. Perf shape N=1024, d_model=1024.
//
// Design: the flash-attention kernel from softmax-attention (#59-family), run once
// per head with a column offset: the kernel's d becomes d_k, and Q/K/V/output reads
// add `head_off` with row stride d_model. Everything else identical: warp-per-row,
// lane-per-key online softmax with float4 I/O, butterfly merge carrying (m, L, acc).
// T59 note: head bases are head*dk into rows of d_model — for dk % 4 != 0 every
// head's base is misaligned and the float4 q/K/V loads and O stores would fault,
// so the scalar flash kernel is an ALIGNMENT FALLBACK (same class as a
// misaligned-range subarray sum), not an all-or-nothing downgrade: the perf
// shape dk=64 always takes the float4 path.
#include <cuda_runtime.h>

#define MHA_WARPS 4
#define MHA_ROWS 4
#define MHA_KV 32

__global__ void __launch_bounds__(128)
mha_flash_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, float* __restrict__ output,
                 int N, int d_model, int dk, int head_off, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * MHA_ROWS + warp;
    const bool row_ok = (m < N);

    const int d4 = dk >> 2;
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + MHA_KV * dk;

    float m_run = -INFINITY;
    float L_run = 0.0f;
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;

    const float* qrow = Q + (size_t)m * d_model + head_off;

    for (int n0 = 0; row_ok && n0 < N; n0 += MHA_KV) {
        const int kn = min(MHA_KV, N - n0);
        for (int idx = threadIdx.x; idx < kn * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] = ((const float4*)(K + (size_t)(n0 + r) * d_model + head_off))[c4];
            ((float4*)sV)[r * d4 + c4] = ((const float4*)(V + (size_t)(n0 + r) * d_model + head_off))[c4];
        }
        __syncthreads();

        int k_idx = n0 + lane;
        if (k_idx < N) {
            const float4* k4 = (const float4*)(sK + lane * dk);
            const float4* v4 = (const float4*)(sV + lane * dk);
            float part = 0.0f;
            for (int c = 0; c < d4; c++) {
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
            for (int c = 0; c < d4; c++) {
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
        for (int c = 0; c < 32; c++) {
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
        ((float4*)(output + (size_t)m * d_model + head_off))[base >> 2] = o;
    }
}

// scalar fallback for dk % 4 != 0
__global__ void __launch_bounds__(128)
mha_flash_scalar_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                        const float* __restrict__ V, float* __restrict__ output,
                        int N, int d_model, int dk, int head_off, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * MHA_ROWS + warp;
    const bool row_ok = (m < N);
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + MHA_KV * dk;
    float m_run = -INFINITY;
    float L_run = 0.0f;
    float acc[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) acc[i] = 0.0f;
    const float* qrow = Q + (size_t)m * d_model + head_off;
    for (int n0 = 0; row_ok && n0 < N; n0 += MHA_KV) {
        const int kn = min(MHA_KV, N - n0);
        for (int idx = threadIdx.x; idx < kn * dk; idx += blockDim.x) {
            int r = idx / dk, c = idx % dk;
            sK[r * dk + c] = K[(size_t)(n0 + r) * d_model + head_off + c];
            sV[r * dk + c] = V[(size_t)(n0 + r) * d_model + head_off + c];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (k_idx < N) {
            const float* k4 = sK + lane * dk;
            const float* v4 = sV + lane * dk;
            float part = 0.0f;
            for (int c = 0; c < dk; c++) part += qrow[c] * k4[c];
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float r = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
            L_run = L_run * r + e;
            for (int c = 0; c < dk; c++) acc[c] = acc[c] * r + e * v4[c];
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
        for (int c = 0; c < dk; c++) {
            float vo = __shfl_xor_sync(0xffffffffu, acc[c], off);
            acc[c] = acc[c] * f + vo * fo;
        }
        m_run = mn;
    }
    float invL = 1.0f / L_run;
    if (lane < dk) output[(size_t)m * d_model + head_off + lane] = acc[lane] * invL;
}

// dk > 128 fallback: pass 1 computes per-row (m, L) with no accumulator; pass 2
// recomputes scores per 128-column chunk and accumulates exp(s - m) * V directly.
__global__ void __launch_bounds__(128)
mha_ml_kernel(const float* __restrict__ Q, const float* __restrict__ K,
              float* __restrict__ ml, int N, int d_model, int dk, int head_off, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp;
    if (m >= N) return;
    const float* qrow = Q + (size_t)m * d_model + head_off;
    float m_run = -INFINITY, L_run = 0.0f;
    for (int n0 = lane; n0 < N; n0 += 32) {
        const float* krow = K + (size_t)n0 * d_model + head_off;
        float part = 0.0f;
        for (int c = 0; c < dk; c++) part += qrow[c] * krow[c];
        float score = part * scale;
        float mn = fmaxf(m_run, score);
        float e = __expf(score - mn);
        float r = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
        L_run = L_run * r + e;
        m_run = mn;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_xor_sync(0xffffffffu, m_run, off);
        float Lo = __shfl_xor_sync(0xffffffffu, L_run, off);
        float mn = fmaxf(m_run, mo);
        float f  = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
        float fo = (mo == -INFINITY) ? 0.0f : __expf(mo - mn);
        L_run = L_run * f + Lo * fo;
        m_run = mn;
    }
    if (lane == 0) { ml[2 * (size_t)m] = m_run; ml[2 * (size_t)m + 1] = L_run; }
}


__global__ void __launch_bounds__(128)
mha_chunk_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, const float* __restrict__ ml,
                 float* __restrict__ output, int N, int d_model, int dk, int head_off,
                 float scale, int c0, int cn) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp;
    if (m >= N) return;
    const float* qrow = Q + (size_t)m * d_model + head_off;
    float mv = ml[2 * (size_t)m], Lv = ml[2 * (size_t)m + 1];
    float acc[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) acc[i] = 0.0f;
    for (int n0 = lane; n0 < N; n0 += 32) {
        const float* krow = K + (size_t)n0 * d_model + head_off;
        const float* vrow = V + (size_t)n0 * d_model + head_off + c0;
        float part = 0.0f;
        for (int c = 0; c < dk; c++) part += qrow[c] * krow[c];
        float e = __expf(part * scale - mv);
        for (int c = 0; c < cn; c++) acc[c] += e * vrow[c];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        for (int c = 0; c < cn; c++) {
            float vo = __shfl_xor_sync(0xffffffffu, acc[c], off);
            acc[c] += vo;
        }
    }
    float invL = 1.0f / Lv;
    for (int c = 0; c < cn; c++)
        if (lane == 0) output[(size_t)m * d_model + head_off + c0 + c] = acc[c] * invL;
}

// Q, K, V, output are device pointers
// CUDA-core fallback entry point (renamed from solve by round 21 so the GB10
// solution_sm121.cu can layer the tensor path on top and delegate the rest).
static void mha_cuda_core_solve(const float* Q, const float* K, const float* V, float* output, int N,
                                int d_model, int h) {
    int dk = d_model / h;
    float scale = 1.0f / sqrtf((float)dk);
    size_t smem = (size_t)2 * MHA_KV * dk * 4;
    int blocks = (N + MHA_ROWS - 1) / MHA_ROWS;
    for (int head = 0; head < h; head++) {
        int off = head * dk;
        if (dk % 4 == 0 && dk <= 128) {
            mha_flash_kernel<<<blocks, MHA_WARPS * 32, smem>>>(Q, K, V, output, N, d_model, dk, off, scale);
        } else if (dk <= 128) {
            mha_flash_scalar_kernel<<<blocks, MHA_WARPS * 32, smem>>>(Q, K, V, output, N, d_model, dk, off, scale);
        } else {
            // wide-head two-pass fallback
            float* ml; cudaMalloc(&ml, (size_t)N * 2 * 4);
            mha_ml_kernel<<<blocks, 128>>>(Q, K, ml, N, d_model, dk, off, scale);
            for (int c0 = 0; c0 < dk; c0 += 128) {
                int cn = min(128, dk - c0);
                mha_chunk_kernel<<<blocks, 128>>>(Q, K, V, ml, output, N, d_model, dk, off,
                                                  scale, c0, cn);
            }
            cudaFree(ml);
        }
    }
    cudaDeviceSynchronize();
}
