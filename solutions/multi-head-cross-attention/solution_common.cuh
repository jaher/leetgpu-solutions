// Multi-head cross-attention (LeetGPU #26, hard): decoder queries (M,H,D)
// attend to ALL encoder keys/values (N,H,D) — no causal mask, M != N allowed.
// Layout (position, head, dim): element [p,h,d] at ((p*H + h)*D + d).
// Perf shape M=1024, N=2048, H=16, D=128: 17.2 GFLOP.
//
// Design: the #12/#74 flash-attention kernel (warp-per-row, lane-per-key
// online softmax, float4 KV staging, (m,L,acc) butterfly merge), one launch
// per head. The head geometry is parameterized: q row stride = kv row
// stride = H*D, head offset = h*D, output stride = H*D (all equal here but
// passed separately — the #74 packed-buffer lesson). D <= 256 with float4
// I/O requires D % 4 == 0. T59 note: head bases are pos*head_stride +
// head*D — for D % 4 != 0 every head's base is misaligned and the float4
// Q/K/V loads and O stores would fault, so the scalar kernel is an
// ALIGNMENT FALLBACK (same class as a misaligned-range subarray sum),
// not an all-or-nothing downgrade: the perf shape D=128 always takes the
// float4 path.
#include <cuda_runtime.h>
#include <math_constants.h>

#define XA_ROWS 4
#define XA_KV 32

template <int D4V>
__global__ void __launch_bounds__(128)
mha_cross_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                 const float* __restrict__ V, float* __restrict__ O,
                 int M, int N, int head_stride, int D, int head_off, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * XA_ROWS + warp;
    const bool row_ok = (m < M);
    // round-14 sweep: when launched with grid.y = H, blockIdx.y supplies
    // the head — one fused launch replaces the H serialized launches
    if (gridDim.y > 1) head_off = blockIdx.y * D;
    const int d4 = D4V;   // compile-time float4s per row -> acc sized exactly
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + XA_KV * D;

    float m_run = -INFINITY, L_run = 0.0f;
    float acc[D4V * 4];   // indexed by DIM, sized to the actual D
    #pragma unroll
    for (int i = 0; i < D4V * 4; i++) acc[i] = 0.0f;
    const float4* qrow = (const float4*)(Q + (size_t)m * head_stride + head_off);

    // STAGING IS BLOCK-UNIFORM: every warp iterates the key loop and stages,
    // only the per-row score/accumulate is row_ok-gated. Gating the whole loop
    // by row_ok leaves dead warps' staging threads idle — a partial block
    // (M % 4 != 0) stages only 1/4 of each KV tile (the #46 block-uniform
    // staging lesson, resurfaced in attention form).
    for (int n0 = 0; n0 < N; n0 += XA_KV) {
        const int kn = min(XA_KV, N - n0);
        for (int idx = threadIdx.x; idx < kn * d4; idx += blockDim.x) {
            int r = idx / d4, c4 = idx % d4;
            ((float4*)sK)[r * d4 + c4] = ((const float4*)(K + (size_t)(n0 + r) * head_stride + head_off))[c4];
            ((float4*)sV)[r * d4 + c4] = ((const float4*)(V + (size_t)(n0 + r) * head_stride + head_off))[c4];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (row_ok && k_idx < N) {
            const float4* k4 = (const float4*)(sK + lane * D);
            const float4* v4 = (const float4*)(sV + lane * D);
            float part = 0.0f;
            for (int c = 0; c < d4; c++) {
                float4 qv = qrow[c];
                float4 kv = k4[c];
                part += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float r = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
            L_run = L_run * r + e;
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
        for (int c = 0; c < D4V * 4; c++) {
            float vo = __shfl_xor_sync(0xffffffffu, acc[c], off);
            acc[c] = acc[c] * f + vo * fo;
        }
        m_run = mn;
    }
    float invL = 1.0f / L_run;
    // each lane writes float4s lane, lane+32, ... — covers any D
    float4* orow = (float4*)(O + (size_t)m * head_stride + head_off);
    for (int f4 = lane; f4 < D / 4; f4 += 32) {
        int b = f4 * 4;
        orow[f4] = make_float4(acc[b+0] * invL, acc[b+1] * invL,
                               acc[b+2] * invL, acc[b+3] * invL);
    }
}

// scalar fallback for D % 4 != 0
__global__ void __launch_bounds__(128)
mha_cross_scalar_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                        const float* __restrict__ V, float* __restrict__ O,
                        int M, int N, int head_stride, int D, int head_off, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * XA_ROWS + warp;
    const bool row_ok = (m < M);
    extern __shared__ float dyn[];
    float* sK = dyn;
    float* sV = dyn + XA_KV * D;
    float m_run = -INFINITY, L_run = 0.0f;
    float acc[256];   // indexed by dim, D <= 256
    #pragma unroll
    for (int i = 0; i < 256; i++) acc[i] = 0.0f;
    const float* qrow = Q + (size_t)m * head_stride + head_off;

    // staging block-uniform (see float4 kernel note)
    for (int n0 = 0; n0 < N; n0 += XA_KV) {
        const int kn = min(XA_KV, N - n0);
        for (int idx = threadIdx.x; idx < kn * D; idx += blockDim.x) {
            int r = idx / D, c = idx % D;
            sK[r * D + c] = K[(size_t)(n0 + r) * head_stride + head_off + c];
            sV[r * D + c] = V[(size_t)(n0 + r) * head_stride + head_off + c];
        }
        __syncthreads();
        int k_idx = n0 + lane;
        if (row_ok && k_idx < N) {
            const float* k4 = sK + lane * D;
            const float* v4 = sV + lane * D;
            float part = 0.0f;
            for (int c = 0; c < D; c++) part += qrow[c] * k4[c];
            float score = part * scale;
            float mn = fmaxf(m_run, score);
            float e = __expf(score - mn);
            float r = (m_run == -INFINITY) ? 0.0f : __expf(m_run - mn);
            L_run = L_run * r + e;
            for (int c = 0; c < D; c++)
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
        for (int c = 0; c < 256; c++) {
            float vo = __shfl_xor_sync(0xffffffffu, acc[c], off);
            acc[c] = acc[c] * f + vo * fo;
        }
        m_run = mn;
    }
    float invL = 1.0f / L_run;
    for (int c = lane; c < D; c += 32)
        O[(size_t)m * head_stride + head_off + c] = acc[c] * invL;
}

// Q, K, V, output are device pointers, layout (position, head, dim).
// CUDA-core fallback entry point (renamed from solve by round 18 so the GB10
// solution_sm121.cu can layer the tensor path on top and delegate the rest).
static void mhca_cuda_core_solve(const float* Q, const float* K, const float* V,
                                 float* output, int M, int N, int H, int D) {
    float scale = 1.0f / sqrtf((float)D);
    int head_stride = H * D;
    int smem = 2 * XA_KV * D * 4;
    // D=256 needs 64KB dynamic smem — opt-in above the 48KB default (GB10 cap 96KB)
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(mha_cross_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(mha_cross_scalar_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    }
    {
        int d4 = D / 4;
        #define XA_LAUNCH(D4V) \
            mha_cross_kernel<D4V><<<dim3((M + XA_ROWS - 1) / XA_ROWS, H), 128, smem>>>(\
                Q, K, V, output, M, N, head_stride, D, 0, scale)
        if (D % 4 == 0 && D <= 256) {
            switch (d4) {
                case 1: XA_LAUNCH(1); break;
                case 2: XA_LAUNCH(2); break;
                case 3: XA_LAUNCH(3); break;
                case 4: XA_LAUNCH(4); break;
                case 8: XA_LAUNCH(8); break;
                case 16: XA_LAUNCH(16); break;
                case 32: XA_LAUNCH(32); break;
                case 64: XA_LAUNCH(64); break;
                default: XA_LAUNCH(16); break;   // d4=16 covers D=64 (unused path)
            }
        } else {
            for (int h = 0; h < H; h++)
                mha_cross_scalar_kernel<<<(M + XA_ROWS - 1) / XA_ROWS, 128, smem>>>(
                    Q, K, V, output, M, N, head_stride, D, h * D, scale);
        }
        #undef XA_LAUNCH
    }
    cudaDeviceSynchronize();
}
