// Differential attention (LeetGPU #148, hard): causal dual-softmax attention
// where each head splits Q/K into halves, computes A1 = softmax(Q1K1^T/√d) and
// A2 = softmax(Q2K2^T/√d) over the causal keys, O = (A1 − λ_h·A2)·V over the
// FULL 2d-dim V, then a per-row RMS norm over the 2d features and a
// (1 − lambda_init) scale. Perf shape S=4096, H=32, d=64 (2d=128).
//
// Design: warp-per-row online-softmax flash with TWO independent softmax
// states (one per half) sharing the staged V tiles, combined at the end as
// O = acc1/L1 − λ·acc2/L2 (both fully rescaled single-map outputs — exact).
// Two-phase per tile (the score/accumulate split that keeps registers small):
//   phase 1 — lane-per-key: score s1/s2 per key into smem; butterfly max.
//   phase 2 — all lanes × all keys: each lane owns feature subset
//     c = j·32 + lane (JMAX = D2/32 registers — 4 at D2=128, vs 2·2d = 256
//     registers for the #53 full-row acc that D2=128 cannot afford) and
//     accumulates e·V over every key. Lane-strided V reads are conflict-free.
// Epilogue: RMS over the 2d features is one butterfly reduce;
// out = (1 − lambda_init)·O·rsqrt(mean(O²) + 1e-5). All-zero O rows hit the
// eps floor and write 0 — the statement's requirement. Staging guards are
// block-uniform (gk < S); the k0 loop bound is block-uniform (the block's
// max m); syncthreads outside per-warp conditions.
#include <cuda_runtime.h>
#include <math_constants.h>

#define DA_ROWS 8                    // rows (warps) per block
#define DA_KV 32                     // key rows staged per smem tile

template <int D2V>
__global__ void __launch_bounds__(256)
da_kernel(const float* __restrict__ Q, const float* __restrict__ K,
          const float* __restrict__ V, const float* __restrict__ lambdas,
          float* __restrict__ out, int S, int H, int d, float scale,
          float one_m_init) {
    constexpr int D2 = D2V;
    constexpr int d_ = D2 / 2;
    constexpr int JMAX = (D2 + 31) / 32;             // features per lane
    // dynamic smem: 4 KV tiles + 2 score arrays
    extern __shared__ float da_smem[];
    float* s_k1 = da_smem;
    float* s_k2 = s_k1 + DA_KV * d_;
    float* s_v1 = s_k2 + DA_KV * d_;
    float* s_v2 = s_v1 + DA_KV * d_;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float* s_s1 = s_v2 + DA_KV * d_ + warp * DA_KV;  // this warp's per-key scores
    float* s_s2 = s_s1 + DA_ROWS * DA_KV;
    const int m = blockIdx.x * DA_ROWS + warp;       // query row
    const int h = blockIdx.y;
    const float lam = lambdas[h];
    const size_t row = ((size_t)m * H + h) * D2;     // (S, H, 2D) layout
    float m1 = -CUDART_INF_F, m2 = -CUDART_INF_F;
    float L1 = 0.f, L2 = 0.f;
    float acc1[JMAX], acc2[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) { acc1[j] = 0.f; acc2[j] = 0.f; }
    const bool row_ok = (m < S);
    const float* q1 = Q + row;
    const float* q2 = Q + row + d_;
    // block-uniform tile bound: the block's largest query row
    const int m_max = min((int)(blockIdx.x * DA_ROWS + DA_ROWS - 1), S - 1);
    for (int k0 = 0; k0 <= m_max; k0 += DA_KV) {
        // block-uniform staging (guarded only by gk < S)
        for (int idx = threadIdx.x; idx < DA_KV * d_; idx += 256) {
            int r = idx / d_, c = idx % d_;
            int gk = k0 + r;
            if (gk < S) {
                size_t krow = ((size_t)gk * H + h) * D2;
                s_k1[r * d_ + c] = K[krow + c];
                s_k2[r * d_ + c] = K[krow + d_ + c];
                s_v1[r * d_ + c] = V[krow + c];
                s_v2[r * d_ + c] = V[krow + d_ + c];
            }
        }
        __syncthreads();
        if (row_ok && k0 <= m) {
            const int kn = min(k0 + DA_KV, m + 1) - k0;   // causal: keys ≤ m
            // phase 1: lane-per-key scores into smem
            for (int t = lane; t < kn; t += 32) {
                float a1 = 0.f, a2 = 0.f;
                for (int c = 0; c < d_; c++) {
                    a1 += q1[c] * s_k1[t * d_ + c];
                    a2 += q2[c] * s_k2[t * d_ + c];
                }
                s_s1[t] = a1 * scale;
                s_s2[t] = a2 * scale;
            }
            __syncwarp();   // score writes by one lane must be visible to all
            float mn1 = m1, mn2 = m2;
            for (int t = lane; t < kn; t += 32) {
                mn1 = fmaxf(mn1, s_s1[t]);
                mn2 = fmaxf(mn2, s_s2[t]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mn1 = fmaxf(mn1, __shfl_xor_sync(0xffffffffu, mn1, off));
                mn2 = fmaxf(mn2, __shfl_xor_sync(0xffffffffu, mn2, off));
            }
            // rescale the OLD accumulators before adding new terms
            float r1 = (m1 == -CUDART_INF_F) ? 0.f : __expf(m1 - mn1);
            float r2 = (m2 == -CUDART_INF_F) ? 0.f : __expf(m2 - mn2);
            #pragma unroll
            for (int j = 0; j < JMAX; j++) { acc1[j] *= r1; acc2[j] *= r2; }
            // phase 2: all lanes × all keys — each lane owns features c = j·32+lane
            float l1 = 0.f, l2 = 0.f;
            for (int t = 0; t < kn; t++) {
                float e1 = __expf(s_s1[t] - mn1);
                float e2 = __expf(s_s2[t] - mn2);
                l1 += e1; l2 += e2;
                #pragma unroll
                for (int j = 0; j < JMAX; j++) {
                    int c = j * 32 + lane;
                    if (c < d_)      { acc1[j] += e1 * s_v1[t * d_ + c]; acc2[j] += e2 * s_v1[t * d_ + c]; }
                    else             { acc1[j] += e1 * s_v2[t * d_ + c - d_]; acc2[j] += e2 * s_v2[t * d_ + c - d_]; }
                }
            }
            // l partials are per-lane over ALL keys — butterfly sum merges them
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                l1 += __shfl_xor_sync(0xffffffffu, l1, off);
                l2 += __shfl_xor_sync(0xffffffffu, l2, off);
            }
            L1 = L1 * r1 + l1 / 32.0f;    // every lane summed all keys: divide out
            L2 = L2 * r2 + l2 / 32.0f;
            m1 = mn1; m2 = mn2;
        }
        __syncthreads();
    }
    if (row_ok) {
        // combine the two maps on their own fully-rescaled scales
        float rms = 0.f;
        #pragma unroll
        for (int j = 0; j < JMAX; j++) {
            int c = j * 32 + lane;
            if (c < D2) {
                float o = acc1[j] / L1 - lam * acc2[j] / L2;
                rms += o * o;
                acc1[j] = o;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            rms += __shfl_xor_sync(0xffffffffu, rms, off);
        float inv = rsqrtf(rms / (float)D2 + 1e-5f) * one_m_init;
        #pragma unroll
        for (int j = 0; j < JMAX; j++) {
            int c = j * 32 + lane;
            if (c < D2) out[row + c] = acc1[j] * inv;
        }
    }
}

// Q, K, V, lambdas, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, const float* lambdas,
                      float* output, int seq_len, int num_heads, int head_dim, float lambda_init) {
    float scale = 1.0f / sqrtf((float)head_dim);
    dim3 grid((seq_len + DA_ROWS - 1) / DA_ROWS, num_heads);
    int D2 = 2 * head_dim;
    // D2=256 tiles need 64 KB + scores — opt in once
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(da_kernel<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             96 * 1024);
        attr_set = true;
    }
    size_t smem = ((size_t)4 * DA_KV * head_dim + 2 * DA_ROWS * DA_KV) * 4;
    switch (D2) {
        case 2:  da_kernel<2><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 4:  da_kernel<4><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 8:  da_kernel<8><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 16: da_kernel<16><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 32: da_kernel<32><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 64: da_kernel<64><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        case 128: da_kernel<128><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
        default: da_kernel<256><<<grid, 256, smem>>>(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, scale, 1.0f - lambda_init); break;
    }
    cudaDeviceSynchronize();
}
