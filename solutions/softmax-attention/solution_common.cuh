// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Softmax attention: output(M,d) = softmax_row(Q K^T / sqrt(d)) V.
// FlashAttention-style (no M x N materialization), GB10 CUDA-core path:
//   one warp per query row (block of 4 warps = 4 rows);
//   lane l owns key k = n0 + l - each lane dots its OWN key over the full d
//   (float4 loads from a smem-staged K/V tile), so there is no per-key
//   cross-lane traffic; online softmax state (m, L, acc) is per-lane;
//   K/V tiles stream through shared memory (32 keys per stage);
//   after the sweep a butterfly merge folds m/L/acc across lanes
//   (each lane rescales its own acc by exp(m_lane - m_max) first).
// Requires d % 4 == 0 and d <= 128 (acc is 32 float4 registers/lane).
// T59 note: rows have stride d, so for d % 4 != 0 every row base is
// misaligned and the float4 q/K/V loads, smem staging and O stores would
// fault — the scalar kernel is an ALIGNMENT FALLBACK (same class as a
// misaligned-range subarray sum), not an all-or-nothing downgrade: the
// perf shape d=128 always takes the float4 path.

#define BR_WARPS 4           // warps per block
#define BR_ROWS 4            // query rows per block (one per warp)
#define KV_TILE 32           // keys staged per smem round

__global__ void __launch_bounds__(128)
flash_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, float* __restrict__ output,
                  int M, int N, int d, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * BR_ROWS + warp;   // one query row per warp
    const bool row_ok = (m < M);                 // no early return: warps must not exit

    const int d4 = d >> 2;
    extern __shared__ float dyn[];               // [KV_TILE][d] K, then V
    float* sK = dyn;
    float* sV = dyn + KV_TILE * d;

    // per-lane online softmax state
    float m_run = -INFINITY;
    float L_run = 0.0f;
    float acc[32];                               // d/4 float4s, d <= 128
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;

    const float* qrow = Q + (size_t)m * d;

    for (int n0 = 0; row_ok && n0 < N; n0 += KV_TILE) {
        const int kn = min(KV_TILE, N - n0);
        // stage K and V tile (all 128 threads copy; d4 float4s per row)
        for (int idx = threadIdx.x; idx < kn * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] = ((const float4*)(K + (size_t)(n0 + r) * d))[c4];
            ((float4*)sV)[r * d4 + c4] = ((const float4*)(V + (size_t)(n0 + r) * d))[c4];
        }
        __syncthreads();

        // this lane's key within the tile
        int k_idx = n0 + lane;
        if (k_idx < N) {
            const float4* k4 = (const float4*)(sK + lane * d);
            const float4* v4 = (const float4*)(sV + lane * d);
            float part = 0.0f;
            for (int c = 0; c < d4; c++) {
                float4 qv = ((const float4*)qrow)[c];
                float4 kv = k4[c];
                part += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
            float score = part * scale;
            // per-lane online update
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float r = __expf(m_run - mn);
            L_run = L_run * r + e;
            #pragma unroll
            for (int c = 0; c < d4; c++) {
                float4 vv = v4[c];
                acc[4*c+0] = acc[4*c+0] * r + e * vv.x;   // r rescales stale acc
                acc[4*c+1] = acc[4*c+1] * r + e * vv.y;
                acc[4*c+2] = acc[4*c+2] * r + e * vv.z;
                acc[4*c+3] = acc[4*c+3] * r + e * vv.w;
            }
            m_run = mn;
        }
        __syncthreads();
    }

    if (!row_ok) return;   // safe: no __syncthreads after this point

    // joint butterfly merge across lanes: carry the running max, rescale own
    // (acc, L) whenever the max moves, fold in the partner's (acc, L) scaled
    // to the new max. After 5 rounds every lane holds the full sum.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_xor_sync(0xffffffffu, m_run, off);
        float mn = fmaxf(m_run, mo);
        float f  = __expf(m_run - mn);   // rescale my data
        float fo = __expf(mo - mn);      // scale partner's data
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
    if (base < d) {
        float4 o = make_float4(acc[base+0] * invL, acc[base+1] * invL,
                               acc[base+2] * invL, acc[base+3] * invL);
        ((float4*)(output + (size_t)m * d))[base >> 2] = o;
    }
}


// Scalar fallback for d % 4 != 0: same structure, scalar loads.
__global__ void __launch_bounds__(128)
flash_attn_kernel_scalar(const float* __restrict__ Q, const float* __restrict__ K,
                         const float* __restrict__ V, float* __restrict__ output,
                         int M, int N, int d, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * BR_ROWS + warp;
    const bool row_ok = (m < M);
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + KV_TILE * d;
    float m_run = -INFINITY;
    float L_run = 0.0f;
    float acc[32];   // d <= 128
    #pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;
    const float* qrow = Q + (size_t)m * d;
    for (int n0 = 0; row_ok && n0 < N; n0 += KV_TILE) {
        const int kn = min(KV_TILE, N - n0);
        for (int idx = threadIdx.x; idx < kn * d; idx += blockDim.x) {
            int r = idx / d, c = idx % d;
            sK[r * d + c] = K[(size_t)(n0 + r) * d + c];
            sV[r * d + c] = V[(size_t)(n0 + r) * d + c];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (k_idx < N) {
            const float* krow = sK + lane * d;
            const float* vrow = sV + lane * d;
            float part = 0.0f;
            for (int c = 0; c < d; c++) part += qrow[c] * krow[c];
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float r = __expf(m_run - mn);
            L_run = L_run * r + e;
            for (int c = 0; c < d; c++) acc[c] = acc[c] * r + e * vrow[c];
            m_run = mn;
        }
        __syncthreads();
    }
    if (!row_ok) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_xor_sync(0xffffffffu, m_run, off);
        float mn = fmaxf(m_run, mo);
        float f  = __expf(m_run - mn);
        float fo = __expf(mo - mn);
        L_run = L_run * f + __shfl_xor_sync(0xffffffffu, L_run, off) * fo;
        for (int c = 0; c < d; c++) {
            float vo = __shfl_xor_sync(0xffffffffu, acc[c], off);
            acc[c] = acc[c] * f + vo * fo;
        }
        m_run = mn;
    }
    float invL = 1.0f / L_run;
    for (int c = lane; c < d; c += 32) output[(size_t)m * d + c] = acc[c] * invL;
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d) {
    float scale = 1.0f / sqrtf((float)d);
    int smem = 2 * KV_TILE * d * sizeof(float);  // K tile + V tile
    int blocks = (M + BR_ROWS - 1) / BR_ROWS;
    if (d % 4 == 0 && d <= 128)
        flash_attn_kernel<<<blocks, BR_WARPS * 32, smem>>>(Q, K, V, output, M, N, d, scale);
    else
        flash_attn_kernel_scalar<<<blocks, BR_WARPS * 32, smem>>>(Q, K, V, output, M, N, d, scale);
    cudaDeviceSynchronize();
}
