// Fused RoPE causal attention with GQA (LeetGPU #153, hard), Llama-style:
// rotate-half RoPE (element d pairs with d+m, m = d/2; cos/sin tables per
// (position, frequency)) fused into the score computation, causal GQA
// attention. Inputs must not be modified. Perf shape Hq=16, Hkv=4 (group 4),
// S=4096, d=64.
//
// Design: the #152 softcapped-SWA structure (block per 8 query rows of one
// head, union tile staged once, per-warp online softmax) with the window =
// the full causal prefix, plus RoPE folded into the score dot:
//   s = Σ_{d<m} [ (q_d·cos_id − q_{d+m}·sin_id)·(k_d·cos_jd − k_{d+m}·sin_jd)
//               + (q_{d+m}·cos_id + q_d·sin_id)·(k_{d+m}·cos_jd + k_d·sin_jd) ]
// Expanding and grouping by position i (query) and j (key), the rotation
// factorizes: s = Σ_d [ (q_d·k_d + q_{d+m}·k_{d+m})·cos_{i−j,d}
//                     + (q_{d+m}·k_d − q_d·k_{d+m})·sin_{i−j,d} ]... only if
// the tables factor as cos_{p,d} = cos(p·θ_d) — NOT assumed here (arbitrary
// tables in [-1,1]). So rotate per position: stage K tile rows PRE-ROTATED
// with row j of the tables (cooperative staging does the rotation inline —
// K rows rotated once per tile instead of once per query), and rotate the
// warp's q with row i once before the walk. Score = plain dot of rotated
// vectors. The rotation math per staged element: 2 loads (k_d, k_{d+m}) +
// 2 FMA × 2 halves — free inside the staging loop.
// RoPE staging detail: element d and d+m of a K row live in the same smem
// tile row; the staging thread that owns c = d also computes the rotated
// d+m element? Each element's rotation needs its PAIR — one thread reads
// both halves: for c < m: s_k[r*D + c] = k_c·cos − k_{c+m}·sin; for c ≥ m:
// s_k[r*D + c] = k_c·cos_{c-m} + k_{c-m}·sin_{c-m}. Threads cover all 2m
// elements; each reads its pair (2 loads). cos/sin tables: (S, m) row-major,
// row j at cos[j*m + (c % m)].
#include <cuda_runtime.h>
#include <math_constants.h>

#define FR_ROWS 8               // query rows (warps) per block

template <int DV>
__global__ void __launch_bounds__(256)
fr_kernel(const float* __restrict__ Q, const float* __restrict__ K,
          const float* __restrict__ V, const float* __restrict__ cos_t,
          const float* __restrict__ sin_t, float* __restrict__ out,
          int Hq, int Hkv, int S, float scale, int Dr, int TILE) {
    const int D = Dr;                        // actual head_dim (≤ DV)
    constexpr int JMAX = (DV + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h = blockIdx.y;                // query head
    const int g = h / (Hq / Hkv);
    const int i0 = blockIdx.x * FR_ROWS;
    const int i = i0 + warp;                 // this warp's query row
    const int row_hi = min(S - 1, i0 + FR_ROWS - 1);
    extern __shared__ float fr_smem[];       // [K tile rotated][V tile][scores 8*FR_TILE]
    float* s_k = fr_smem;
    float* s_v = s_k + TILE * D;
    float* s_sc = s_v + TILE * D;         // per-warp score rows
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    const bool row_ok = (i < S);
    // rotate this warp's query with row i of the tables (into registers —
    // 2m elements, lane-strided; qr[c] held implicitly by re-reading? register
    // array indexed by runtime lane slot — store to smem row instead: reuse
    // the tail of the score buffer)
    float* s_qr = s_sc + FR_ROWS * TILE;  // per-warp rotated query rows
    // NOTE: all warps of the block share head h but have DIFFERENT rows i —
    // each warp needs its own rotated q. Store per-warp: s_qr + warp*D.
    float* s_qw = s_qr + warp * D;
    if (row_ok) {
        const int m2 = D / 2;
        const float* ci = cos_t + (size_t)i * m2;
        const float* si = sin_t + (size_t)i * m2;
        const float* q = Q + ((size_t)h * S + i) * D;
        for (int c = lane; c < D; c += 32) {
            if (c < m2) {
                int dp = c + m2;
                s_qw[c] = q[c] * ci[c] - q[dp] * si[c];
            } else {
                int dp = c - m2;
                s_qw[c] = q[c] * ci[dp] + q[dp] * si[dp];
            }
        }
    }
    for (int t0 = 0; t0 <= row_hi; t0 += TILE) {
        const int tn = min(TILE, row_hi - t0 + 1);
        // cooperative staging: rotate K rows with row (t0+r) of the tables
        for (int idx = threadIdx.x; idx < tn * D; idx += 256) {
            int r = idx / D, c = idx % D;
            int pos = t0 + r;
            const int m2 = D / 2;
            const float* cj = cos_t + (size_t)pos * m2;
            const float* sj = sin_t + (size_t)pos * m2;
            size_t off = ((size_t)g * S + pos) * D;
            if (c < m2) {
                int dp = c + m2;
                s_k[r * D + c] = K[off + c] * cj[c] - K[off + dp] * sj[c];
            } else {
                int dp = c - m2;
                s_k[r * D + c] = K[off + c] * cj[dp] + K[off + dp] * sj[dp];
            }
            s_v[r * D + c] = V[off + c];
        }
        __syncthreads();
        if (row_ok) {
            const int hi = min(t0 + tn - 1, i);   // causal: keys ≤ i
            float mn = m;
            for (int r = 0; r <= hi - t0 && r < tn; r++) {
                float part = 0.f;
                for (int c = lane; c < D; c += 32) part += s_qw[c] * s_k[r * D + c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    part += __shfl_xor_sync(0xffffffffu, part, off);
                float sc = part * scale;
                s_sc[warp * TILE + r] = sc;
                mn = fmaxf(mn, sc);
            }
            float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
            #pragma unroll
            for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
            Lacc *= r_old;
            for (int r = 0; r <= hi - t0 && r < tn; r++) {
                float e = __expf(s_sc[warp * TILE + r] - mn);
                Lacc += e;
                #pragma unroll
                for (int j = 0; j < JMAX; j++) {
                    int c = j * 32 + lane;
                    if (c < D) acc[j] += e * s_v[r * D + c];
                }
            }
            m = mn;
        }
        __syncthreads();
    }
    if (row_ok) {
        #pragma unroll
        for (int j = 0; j < JMAX; j++) {
            int c = j * 32 + lane;
            if (c < D) out[((size_t)h * S + i) * D + c] = acc[j] / Lacc;
        }
    }
}


// GQA-shared variant: block covers G query heads (one KV head) × 4 rows —
// G·4 warps; the rotated-K tile is staged once for all of them (G× less K/V
// traffic). Dispatch guards G ∈ {2, 4} and head_dim ≤ 128.
#define FR_GROWS 4
template <int DV, int G>
__global__ void __launch_bounds__(G * FR_GROWS * 32)
fr_kernelG(const float* __restrict__ Q, const float* __restrict__ K,
           const float* __restrict__ V, const float* __restrict__ cos_t,
           const float* __restrict__ sin_t, float* __restrict__ out,
           int Hq, int Hkv, int S, float scale, int Dr, int TILE) {
    const int D = Dr;
    constexpr int JMAX = (DV + 31) / 32;
    constexpr int NW = G * FR_GROWS;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = blockIdx.y;                     // KV head
    const int i0 = blockIdx.x * FR_GROWS;
    const int warp_row = warp % FR_GROWS;
    const int warp_h = warp / FR_GROWS;
    const int h = g * G + warp_h;
    const int i = i0 + warp_row;
    const int row_hi = min(S - 1, i0 + FR_GROWS - 1);
    extern __shared__ float fr_smem[];            // [K][V][scores NW*TILE][qr NW*D]
    float* s_k = fr_smem;
    float* s_v = s_k + TILE * D;
    float* s_sc = s_v + TILE * D;
    float* s_qr = s_sc + NW * TILE;
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    const bool row_ok = (i < S) && (h < Hq);
    if (row_ok) {
        const int m2 = D / 2;
        const float* ci = cos_t + (size_t)i * m2;
        const float* si = sin_t + (size_t)i * m2;
        const float* q = Q + ((size_t)h * S + i) * D;
        float* s_qw = s_qr + warp * D;
        for (int c = lane; c < D; c += 32) {
            if (c < m2) {
                int dp = c + m2;
                s_qw[c] = q[c] * ci[c] - q[dp] * si[c];
            } else {
                int dp = c - m2;
                s_qw[c] = q[c] * ci[dp] + q[dp] * si[dp];
            }
        }
    }
    for (int t0 = 0; t0 <= row_hi; t0 += TILE) {
        const int tn = min(TILE, row_hi - t0 + 1);
        for (int idx = threadIdx.x; idx < tn * D; idx += NW * 32) {
            int r = idx / D, c = idx % D;
            int pos = t0 + r;
            const int m2 = D / 2;
            const float* cj = cos_t + (size_t)pos * m2;
            const float* sj = sin_t + (size_t)pos * m2;
            size_t off = ((size_t)g * S + pos) * D;
            if (c < m2) {
                int dp = c + m2;
                s_k[r * D + c] = K[off + c] * cj[c] - K[off + dp] * sj[c];
            } else {
                int dp = c - m2;
                s_k[r * D + c] = K[off + c] * cj[dp] + K[off + dp] * sj[dp];
            }
            s_v[r * D + c] = V[off + c];
        }
        __syncthreads();
        if (row_ok) {
            const int hi = min(t0 + tn - 1, i);
            const float* s_qw = s_qr + warp * D;
            float mn = m;
            for (int r = 0; r <= hi - t0 && r < tn; r++) {
                float part = 0.f;
                for (int c = lane; c < D; c += 32) part += s_qw[c] * s_k[r * D + c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    part += __shfl_xor_sync(0xffffffffu, part, off);
                float sc = part * scale;
                s_sc[warp * TILE + r] = sc;
                mn = fmaxf(mn, sc);
            }
            float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
            #pragma unroll
            for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
            Lacc *= r_old;
            for (int r = 0; r <= hi - t0 && r < tn; r++) {
                float e = __expf(s_sc[warp * TILE + r] - mn);
                Lacc += e;
                #pragma unroll
                for (int j = 0; j < JMAX; j++) {
                    int c = j * 32 + lane;
                    if (c < D) acc[j] += e * s_v[r * D + c];
                }
            }
            m = mn;
        }
        __syncthreads();
    }
    if (row_ok) {
        #pragma unroll
        for (int j = 0; j < JMAX; j++) {
            int c = j * 32 + lane;
            if (c < D) out[((size_t)h * S + i) * D + c] = acc[j] / Lacc;
        }
    }
}

// Q, K, V, cos, sin, output are device pointers.
// CUDA-core fallback entry point (renamed from solve by round 18 so the GB10
// solution_sm121.cu can layer the tensor path on top and delegate the rest).
static void fr_cuda_core_solve(const float* Q, const float* K, const float* V,
                               const float* cos, const float* sin, float* output,
                               int num_q_heads, int num_kv_heads,
                               int seq_len, int head_dim) {
    float scale = rsqrtf((float)head_dim);
    int group = num_q_heads / num_kv_heads;
    if ((group == 2 || group == 4) && head_dim <= 128 && head_dim >= 2) {
        int tileG = 22528 / (2 * head_dim);
        if (tileG > 128) tileG = 128;
        if (tileG < 1) tileG = 1;
        dim3 gridG((seq_len + FR_GROWS - 1) / FR_GROWS, num_kv_heads);
        int nw = group * FR_GROWS;
        int nth = nw * 32;
        size_t smemG = ((size_t)2 * tileG * head_dim + nw * tileG + nw * head_dim) * 4;
        static bool attrG = false;
        if (!attrG) {
            cudaFuncSetAttribute(fr_kernelG<128, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            cudaFuncSetAttribute(fr_kernelG<128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            cudaFuncSetAttribute(fr_kernelG<64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            cudaFuncSetAttribute(fr_kernelG<64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            attrG = true;
        }
        auto launchG = [&](auto k) { k<<<gridG, nth, smemG>>>(Q, K, V, cos, sin, output,
                                       num_q_heads, num_kv_heads, seq_len, scale, head_dim, tileG); };
        if (group == 4) {
            switch (head_dim) {
            case 2: launchG(fr_kernelG<2, 4>); break;
            case 4: launchG(fr_kernelG<4, 4>); break;
            case 8: launchG(fr_kernelG<8, 4>); break;
            case 16: launchG(fr_kernelG<16, 4>); break;
            case 32: launchG(fr_kernelG<32, 4>); break;
            case 64: launchG(fr_kernelG<64, 4>); break;
            default: launchG(fr_kernelG<128, 4>); break;
            }
        } else {
            switch (head_dim) {
            case 2: launchG(fr_kernelG<2, 2>); break;
            case 4: launchG(fr_kernelG<4, 2>); break;
            case 8: launchG(fr_kernelG<8, 2>); break;
            case 16: launchG(fr_kernelG<16, 2>); break;
            case 32: launchG(fr_kernelG<32, 2>); break;
            case 64: launchG(fr_kernelG<64, 2>); break;
            default: launchG(fr_kernelG<128, 2>); break;
            }
        }
        cudaDeviceSynchronize();
        return;
    }
    int tile = 22528 / (2 * head_dim);
    if (tile > 128) tile = 128;
    if (tile < 1) tile = 1;
    dim3 grid((seq_len + FR_ROWS - 1) / FR_ROWS, num_q_heads);
    size_t smem = ((size_t)2 * tile * head_dim + FR_ROWS * tile + FR_ROWS * head_dim) * 4;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(fr_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(fr_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(fr_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(fr_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(fr_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(fr_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(fr_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr_set = true;
    }
    switch (head_dim) {
        case 2:   fr_kernel<2><<<grid, 256, smem>>>(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale, head_dim, tile); break;
        case 4:   fr_kernel<4><<<grid, 256, smem>>>(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale, head_dim, tile); break;
        case 8:   fr_kernel<8><<<grid, 256, smem>>>(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale, head_dim, tile); break;
        case 16:  fr_kernel<16><<<grid, 256, smem>>>(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale, head_dim, tile); break;
        case 32:  fr_kernel<32><<<grid, 256, smem>>>(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale, head_dim, tile); break;
        case 64:  fr_kernel<64><<<grid, 256, smem>>>(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale, head_dim, tile); break;
        default:  fr_kernel<128><<<grid, 256, smem>>>(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len, scale, head_dim, tile); break;
    }
    cudaDeviceSynchronize();
}
