// Speculative tree attention, verification step (LeetGPU #132, hard): node i
// attends to all P context tokens plus its ancestors-or-self in the draft
// tree (parents[i] < i, so a forward pass builds each node's ancestor set
// from its parent's). Perf shape P=8192, T=64, H=32, D=128.
//
// Design: two kernels.
//   1. ta_mask: one thread per node walks parents[] up to the root
//      (chain length ≤ T = 128) and packs the ancestor-or-self bitmask into
//      mask[i] (uint64 words, T ≤ 128 → 2 words). O(T²/64) bits total.
//   2. ta_attn: one warp per (node, head) — grid (T, H). Stage the context
//      KV in smem tiles (CHUNK rows × D ≤ 256) cooperatively across the
//      block's 8 warps (all warps of a block share the same node? No — one
//      WARP per (node, head) with block = 8 warps = 8 heads of one node:
//      grid (T, H/8); all 8 warps share the node → the context tile is
//      staged once per 8 heads. 8 heads × D... the KV tile rows are
//      (P × H × D): head h's rows start at h*D — different heads read
//      DIFFERENT D-slices! Context rows for head h: K_cache[s*H + h)*D..
//      An 8-head block needs 8 different slices — sharing doesn't apply
//      across heads. So one warp per (node, head) with block = 8 warps = 8
//      NODES of one head: grid (T/8, H) — all 8 warps read the SAME head's
//      context rows → stage once cooperatively ✓ 8× less context traffic.
//      Tree KV: T ≤ 128 rows total — stage the whole tree KV for the head
//      in smem once per block (128 × 256 × 4 × 2 = 256KB too big at D=256;
//      at D=128: 128KB — over 96KB). Tree rows per warp: each warp only
//      needs its own node's ancestors (≤ its depth + 1 ≤ 128, usually few).
//      Simplest: tree K/V read from GLOBAL per warp (small: the ancestor
//      chain ≤ 128 rows, dots lane-parallel) — no smem for the tree part.
//      Context: smem tiles CHUNK=2048 rows staged cooperatively (2048×D×4 =
//      1MB at D=128?? No — tile is (CHUNK, D) for ONE head = 2048·128·4 =
//      1MB. Too big! Chunk must be ≤ 96KB/4/D = 192 rows at D=128 → CHUNK
//      = 128 rows. 8192/128 = 64 tiles × (128·128·4 = 64KB) staged by 256
//      threads. Per warp: rows striped for score dots? All 8 warps consume
//      the same tile (different nodes, same head): each warp computes its
//      node's scores over the tile's 128 rows — lane-strided D dot + 5
//      shuffles per row. Then e accumulate per warp... the V accumulate:
//      acc[D] per warp with lane-partitioned features ✓ (D ≤ 256 → 8
//      slots).
//   Combine per node: softmax over ctx (P rows) + ancestors (chain):
//   two-pass online: (m, L) over ctx tiles, then the tree chain, then
//   normalize. Tree scores need their own max handling: after the ctx
//   (m, L), run the chain with the same online update.
#include <cuda_runtime.h>
#include <math_constants.h>

#define TA_NODES 8              // nodes (warps) per block

__global__ void ta_mask(const int* __restrict__ parents, unsigned long long* __restrict__ mask,
                        int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T) return;
    unsigned long long m0 = 0, m1 = 0;      // T ≤ 128 → words 0 (bits 0-63), 1 (64-127)
    int p = i;
    while (p >= 0) {
        if (p < 64) m0 |= 1ULL << p;
        else m1 |= 1ULL << (p - 64);
        p = parents[p];
    }
    mask[2 * i] = m0;
    mask[2 * i + 1] = m1;
}

template <int DV>
__global__ void __launch_bounds__(256)
ta_attn(const float* __restrict__ Q, const float* __restrict__ Kc,
        const float* __restrict__ Vc, const float* __restrict__ Kt,
        const float* __restrict__ Vt, const unsigned long long* __restrict__ mask,
        float* __restrict__ out, int P, int T, int H, float scale, int CHUNK, int Dr) {
    const int D = Dr;                        // actual head_dim (≤ DV)
    constexpr int JMAX = (DV + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h = blockIdx.y;                 // query head
    const int node = blockIdx.x * TA_NODES + warp;
    const bool node_ok = node < T;
    const float* q = Q + ((size_t)node * H + h) * D;
    extern __shared__ float ta_smem[];        // [K tile][V tile][scores TA_CHUNK]
    float* s_k = ta_smem;
    float* s_v = s_k + CHUNK * D;
    float* s_sc = s_v + CHUNK * D + warp * CHUNK;   // per-warp tile scores
    unsigned long long m0 = 0, m1 = 0;
    if (node_ok) { m0 = mask[2 * node]; m1 = mask[2 * node + 1]; }
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    // context pass: tiles staged cooperatively, consumed per-warp
    for (int t0 = 0; t0 < P; t0 += CHUNK) {
        const int tn = min(CHUNK, P - t0);
        for (int idx = threadIdx.x; idx < tn * D; idx += 256) {
            int r = idx / D, c = idx % D;
            size_t off = ((size_t)(t0 + r) * H + h) * D + c;
            s_k[r * D + c] = Kc[off];
            s_v[r * D + c] = Vc[off];
        }
        __syncthreads();
        if (node_ok) {
            float mn = m;
            for (int r = 0; r < tn; r++) {
                float part = 0.f;
                for (int c = lane; c < D; c += 32) part += q[c] * s_k[r * D + c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    part += __shfl_xor_sync(0xffffffffu, part, off);
                float sc = part * scale;
                s_sc[r] = sc;
                mn = fmaxf(mn, sc);
            }
            float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
            #pragma unroll
            for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
            Lacc *= r_old;
            for (int r = 0; r < tn; r++) {
                float e = __expf(s_sc[r] - mn);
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
    // tree pass: this node's ancestors-or-self (bits from the mask), read
    // directly from global (chain ≤ 128 rows, dots lane-parallel)
    if (node_ok) {
        for (int j = 0; j < T; j += 64) {
            unsigned long long bits = (j == 0) ? m0 : m1;
            while (bits) {
                int b = __ffsll(bits) - 1;
                bits &= bits - 1;
                int jt = j + b;
                const float* kt = Kt + ((size_t)jt * H + h) * D;
                const float* vt = Vt + ((size_t)jt * H + h) * D;
                float part = 0.f;
                for (int c = lane; c < D; c += 32) part += q[c] * kt[c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    part += __shfl_xor_sync(0xffffffffu, part, off);
                float sc = part * scale;
                float mn = fmaxf(m, sc);
                float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
                float r_new = __expf(sc - mn);
                #pragma unroll
                for (int jj = 0; jj < JMAX; jj++) {
                    int c = jj * 32 + lane;
                    if (c < D) acc[jj] = acc[jj] * r_old + r_new * vt[c];
                }
                Lacc = Lacc * r_old + r_new;
                m = mn;
            }
        }
        #pragma unroll
        for (int j = 0; j < JMAX; j++) {
            int c = j * 32 + lane;
            if (c < D) out[((size_t)node * H + h) * D + c] = acc[j] / Lacc;
        }
    }
}

// Q, K_cache, V_cache, K_tree, V_tree, parents, output are device pointers.
// Arch-neutral pieces: the ancestor-mask prepass and the CUDA-core fallback
// path (odd D, small T, T > 128), factored out of solve() by round 21 so
// the sm_121 file can gate D==128 && 32<=T<=128 to its 3xTF32 tensor flash.
// Each solution_sm*.cu defines solve() itself and dispatches.
unsigned long long* sta_alloc_mask(const int* parents, int T) {
    unsigned long long* d_mask;
    cudaMalloc(&d_mask, (size_t)T * 2 * 8);
    ta_mask<<<(T + 127) / 128, 128>>>(parents, d_mask, T);
    return d_mask;
}

void sta_cuda_core_solve(const float* Q, const float* K_cache, const float* V_cache,
                         const float* K_tree, const float* V_tree, const int* parents,
                         float* output, int P, int T, int H, int D,
                         unsigned long long* d_mask) {
    float scale = rsqrtf((float)D);
    int chunk = 23552 / (2 * D);
    if (chunk > 128) chunk = 128;
    if (chunk < 1) chunk = 1;
    dim3 grid((T + TA_NODES - 1) / TA_NODES, H);
    size_t smem = ((size_t)2 * chunk * D + 8 * chunk) * 4;   // scores: 8 warps
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(ta_attn<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(ta_attn<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(ta_attn<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(ta_attn<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr_set = true;
    }
    switch (D) {
        case 2:   ta_attn<2><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
        case 4:   ta_attn<4><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
        case 8:   ta_attn<8><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
        case 16:  ta_attn<16><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
        case 32:  ta_attn<32><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
        case 64:  ta_attn<64><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
        case 128: ta_attn<128><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
        default:  ta_attn<256><<<grid, 256, smem>>>(Q, K_cache, V_cache, K_tree, V_tree, d_mask, output, P, T, H, scale, chunk, D); break;
    }
    cudaDeviceSynchronize();
    cudaFree(d_mask);
}
