// Paged chunked-prefill attention with GQA (LeetGPU #145, hard): mixed batch
// (decode q_len=1 + prefill chunks) over a paged KV cache. Query token i of
// sequence s sits at position p_i = L−n+i and attends causally to tokens
// 0..p_i located through block_table[s, t/bs]. GQA: query head h maps to KV
// head h/(Hq/Hkv). Scores at ±100 → subtract the row max.
//
// Design: one warp per (query token, query head); block = 32 threads, grid
// (total_q, Hq). Each warp stages its sequence's KV tiles (never crossing a
// physical block boundary) and runs the two-pass online softmax (tile max,
// then exp-accumulate) with lane-partitioned features. The first cut was this
// structure and passed all cases; at the perf shape K/V are re-read 8× (the 8
// query heads of a GQA group share one KV head, each warp staging alone) and
// the two-pass dot doubles score work — the restructure that shares staged
// tiles across the group is the recorded next step.
#include <cuda_runtime.h>
#include <math_constants.h>

#define PP_TILE 32              // cache rows staged per sub-tile
#define PP_WARPS 1              // one warp per block

template <int DV>
__global__ void __launch_bounds__(32)
pp_kernel(const float* __restrict__ Q, const float* __restrict__ Kc,
          const float* __restrict__ Vc, const int* __restrict__ btable,
          const int* __restrict__ ctxl, const int* __restrict__ cuq,
          float* __restrict__ out, int nq, int Hq, int Hkv, int bs,
          int maxb, float scale) {
    constexpr int D = DV;
    constexpr int JMAX = (D + 31) / 32;      // features per lane (D ≤ 256)
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x;                // query token (global row)
    const int h = blockIdx.y;                // query head
    // find the sequence for row i: cu_seqlens is small (≤ 65 seqs) — linear scan
    int seq = 0;
    while (seq + 1 < nq && cuq[seq + 1] <= i) seq++;
    const int L = ctxl[seq];
    const int n = cuq[seq + 1] - cuq[seq];
    const int p = L - n + (i - cuq[seq]);    // query position
    const int g = h / (Hq / Hkv);            // KV head
    const int dr = Hkv * D;                  // cache row stride (per token)
    const float* q = Q + ((size_t)i * Hq + h) * D;
    extern __shared__ float pp_smem[];       // [PP_TILE*D K][PP_TILE*D V][PP_TILE scores]
    float* s_k = pp_smem;
    float* s_v = pp_smem + PP_TILE * DV;
    float* s_sc = pp_smem + 2 * PP_TILE * DV;
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    int t0 = 0;                              // next cache token to process
    while (t0 <= p) {
        const int slot0 = t0 % bs;           // offset within that block
        // stage tile rows; a tile never crosses a physical block boundary —
        // the loop stops at the block end and the next iteration re-looks-up
        const int room = bs - slot0;
        const int tn = min(min(p - t0 + 1, room), PP_TILE);
        for (int idx = lane; idx < tn * D; idx += 32) {
            int r = idx / D, c = idx % D;
            int tok = t0 + r;
            int blk = btable[seq * maxb + tok / bs];
            int slot = tok % bs;
            size_t off = ((size_t)blk * bs + slot) * dr + (size_t)g * D + c;
            s_k[r * D + c] = Kc[off];
            s_v[r * D + c] = Vc[off];
        }
        __syncwarp();
        float mn = m;
        for (int r = 0; r < tn; r++) {
            float part = 0.f;
            for (int c = lane; c < D; c += 32) part += q[c] * s_k[r * D + c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                part += __shfl_xor_sync(0xffffffffu, part, off);
            float sc = part * scale;
            s_sc[r] = sc;                        // cache — pass 2 reuses it
            mn = fmaxf(mn, sc);
        }
        float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        #pragma unroll
        for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
        Lacc *= r_old;
        for (int r = 0; r < tn; r++) {
            float e = __expf(s_sc[r] - mn);      // cached score from pass 1
            Lacc += e;
            #pragma unroll
            for (int j = 0; j < JMAX; j++) {
                int c = j * 32 + lane;
                if (c < D) acc[j] += e * s_v[r * D + c];
            }
        }
        m = mn;
        t0 += tn;
    }
    #pragma unroll
    for (int j = 0; j < JMAX; j++) {
        int c = j * 32 + lane;
        if (c < D) out[((size_t)i * Hq + h) * D + c] = acc[j] / Lacc;
    }
}


// Shared-tile variant for GQA groups ≥ 8: block = 8 warps = 8 consecutive query
// heads of one token, all mapping to the SAME KV head — the KV tile is staged
// ONCE cooperatively by all 256 threads and consumed by 8 warps (8× less K/V
// traffic than warp-per-head staging).
#define PP_W8 8
template <int DV, int G>
__global__ void __launch_bounds__(256)
pp_kernel8(const float* __restrict__ Q, const float* __restrict__ Kc,
           const float* __restrict__ Vc, const int* __restrict__ btable,
           const int* __restrict__ ctxl, const int* __restrict__ cuq,
           float* __restrict__ out, int nq, int Hq, int Hkv, int bs,
           int maxb, float scale) {
    constexpr int D = DV;
    constexpr int JMAX = (D + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int i = blockIdx.x;                    // query token
    const int g = blockIdx.y;                    // KV head
    int seq = 0;
    while (seq + 1 < nq && cuq[seq + 1] <= i) seq++;
    const int L = ctxl[seq];
    const int n = cuq[seq + 1] - cuq[seq];
    const int p = L - n + (i - cuq[seq]);
    const int h0 = g * G;                        // first query head of this group
    const int h = h0 + warp;                     // this warp's query head
    const int dr = Hkv * D;
    const float* q = Q + ((size_t)i * Hq + h) * D;
    extern __shared__ float pp_smem[];           // [K tile][V tile][scores]
    float* s_k = pp_smem;
    float* s_v = pp_smem + PP_TILE * D;
    float* s_sc = pp_smem + 2 * PP_TILE * D;
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    int t0 = 0;
    while (t0 <= p) {
        const int slot0 = t0 % bs;
        const int room = bs - slot0;
        const int tn = min(min(p - t0 + 1, room), PP_TILE);
        // cooperative staging: all G warps stage the shared tile
        for (int idx = threadIdx.x; idx < tn * D; idx += G * 32) {
            int r = idx / D, c = idx % D;
            int tok = t0 + r;
            int blk = btable[seq * maxb + tok / bs];
            int slot = tok % bs;
            size_t off = ((size_t)blk * bs + slot) * dr + (size_t)g * D + c;
            s_k[r * D + c] = Kc[off];
            s_v[r * D + c] = Vc[off];
        }
        __syncthreads();
        // pass 1: scores for THIS warp's query head
        float mn = m;
        for (int r = 0; r < tn; r++) {
            float part = 0.f;
            for (int c = lane; c < D; c += 32) part += q[c] * s_k[r * D + c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                part += __shfl_xor_sync(0xffffffffu, part, off);
            float sc = part * scale;
            s_sc[r * G + warp] = sc;         // per-warp score slots
            mn = fmaxf(mn, sc);
        }
        float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        #pragma unroll
        for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
        Lacc *= r_old;
        for (int r = 0; r < tn; r++) {
            float e = __expf(s_sc[r * G + warp] - mn);
            Lacc += e;
            #pragma unroll
            for (int j = 0; j < JMAX; j++) {
                int c = j * 32 + lane;
                if (c < D) acc[j] += e * s_v[r * D + c];
            }
        }
        m = mn;
        __syncthreads();                          // all warps done with the tile
        t0 += tn;
    }
    #pragma unroll
    for (int j = 0; j < JMAX; j++) {
        int c = j * 32 + lane;
        if (c < D) out[((size_t)i * Hq + h) * D + c] = acc[j] / Lacc;
    }
}

// Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output are device pointers
extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, const int* cu_seqlens_q,
                      float* output, int num_seqs, int total_q, int num_q_heads, int num_kv_heads,
                      int head_dim, int block_size, int max_blocks_per_seq) {
    (void)num_seqs;
    float scale = rsqrtf((float)head_dim);
    int group = num_q_heads / num_kv_heads;
    size_t smem8 = (size_t)2 * PP_TILE * head_dim * 4 + PP_TILE * PP_W8 * 4;
    if ((group == 2 || group == 4 || group == 8) && num_q_heads == num_kv_heads * group) {
        dim3 grid8(total_q, num_kv_heads);
        int nth = group * 32;
        size_t smemG = (size_t)2 * PP_TILE * head_dim * 4 + PP_TILE * group * 4;
        static bool attr8 = false;
        if (!attr8) {
            cudaFuncSetAttribute(pp_kernel8<256, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 64 * 1024 + PP_TILE * PP_W8 * 4);
            attr8 = true;
        }
        auto launch8 = [&](auto k) { k<<<grid8, nth, smemG>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); };
        if (group == 8) {
            switch (head_dim) {
            case 2: launch8(pp_kernel8<2, 8>); break;
            case 4: launch8(pp_kernel8<4, 8>); break;
            case 8: launch8(pp_kernel8<8, 8>); break;
            case 16: launch8(pp_kernel8<16, 8>); break;
            case 32: launch8(pp_kernel8<32, 8>); break;
            case 64: launch8(pp_kernel8<64, 8>); break;
            case 128: launch8(pp_kernel8<128, 8>); break;
            default: launch8(pp_kernel8<256, 8>); break;
            }
        } else if (group == 4) {
            switch (head_dim) {
            case 2: launch8(pp_kernel8<2, 4>); break;
            case 4: launch8(pp_kernel8<4, 4>); break;
            case 8: launch8(pp_kernel8<8, 4>); break;
            case 16: launch8(pp_kernel8<16, 4>); break;
            case 32: launch8(pp_kernel8<32, 4>); break;
            case 64: launch8(pp_kernel8<64, 4>); break;
            case 128: launch8(pp_kernel8<128, 4>); break;
            default: launch8(pp_kernel8<256, 4>); break;
            }
        } else {
            switch (head_dim) {
            case 2: launch8(pp_kernel8<2, 2>); break;
            case 4: launch8(pp_kernel8<4, 2>); break;
            case 8: launch8(pp_kernel8<8, 2>); break;
            case 16: launch8(pp_kernel8<16, 2>); break;
            case 32: launch8(pp_kernel8<32, 2>); break;
            case 64: launch8(pp_kernel8<64, 2>); break;
            case 128: launch8(pp_kernel8<128, 2>); break;
            default: launch8(pp_kernel8<256, 2>); break;
            }
        }
        cudaDeviceSynchronize();
        return;
    }
    dim3 grid(total_q, num_q_heads);
    size_t smem = (size_t)2 * PP_TILE * head_dim * 4 + PP_TILE * 4;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(pp_kernel<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             64 * 1024);
        attr_set = true;
    }
    switch (head_dim) {
        case 2:   pp_kernel<2><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 4:   pp_kernel<4><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 8:   pp_kernel<8><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 16:  pp_kernel<16><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 32:  pp_kernel<32><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 64:  pp_kernel<64><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 128: pp_kernel<128><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        default:  pp_kernel<256><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
    }
    cudaDeviceSynchronize();
}
