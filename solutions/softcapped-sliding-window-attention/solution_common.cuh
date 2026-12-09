// Softcapped sliding-window attention with GQA (LeetGPU #152, hard), Gemma-2
// local layers: score = softcap·tanh(QK^T/(√d·softcap)), causal + window
// (j ∈ [max(0, i−w+1), i]), softmax over the window, GQA g = h/(Hq/Hkv).
// Perf shape Hq=16, Hkv=4 (group 4), S=4096, d=64, w=1024, cap=10 — each row
// attends to ≤ 1024 of 4096 keys.
//
// Design: one warp per (query head, query row) — the #53/#148 two-phase tile
// structure: stage the KV rows of the window in smem tiles (window ≤ 1024 →
// tile 128 rows × d ≤ 128), per-row score with the tanh cap, tile max,
// exp-accumulate with cached scores. grid (S, Hq), 8 warps? No — one warp per
// row: grid (S, Hq) blocks of 32 threads; warps in the same block share nothing
// (different rows of the same head share the KV window!). Better: block per
// (row-chunk of 8, head): 8 warps = 8 consecutive rows of one head — their
// windows OVERLAP but start positions differ by 1; each warp stages its own
// window slice = 8× re-read of K/V. With w=1024 and S=4096: K/V traffic =
// Hq·Σ|W(i)|·d = 16·(1024·4096-ish)·64·2·4B — 34 GB. Sharing would help but
// windows shift per row; the simple warp-per-row is the family pattern —
// measure first, optimize if needed. Actually — block per (8 rows, KV head)
// with the 4 query heads of a group ALSO sharing: the KV rows for row-window
// [i-1023, i] — warps with rows i..i+7 need windows spanning [i-1023, i+7]:
// stage the UNION window (1024+7 rows) once cooperatively, each warp reads its
// sub-window. Union = 1031 rows × 64 d × 4B × 2 (K,V) = 528KB — too big for
// smem. Sub-tile the union: stage tile T of the union (128 rows), all 8 warps
// consume the rows within their own window ∩ tile. Scores/accs per warp.
// Doable: tile stage loop cooperative; per-warp pass 1 computes scores for
// rows in [wstart_i, min(i, tile_end)] ∩ window; mn per warp; pass 2 same
// range; the ONLINE state (m, L, acc) persists across tiles per warp ✓.
// The tile range [t0, t0+128) intersects warp row i's window [max(0,i-w+1), i]:
// lo = max(t0, i-w+1, 0), hi = min(t0+127, i) — nonempty iff lo ≤ hi.
// Staging bound: tiles run from global tile start = block's row0-w+1 (clamped
// 0) to block's last row. All warps in the block iterate the SAME tile
// sequence (block-uniform!) — staging cooperative, consumption per-warp
// guarded. The tile walk: t0 from max(0, row0-w+1) up to row7.
#include <cuda_runtime.h>
#include <math_constants.h>

#define SW_TILE 128             // KV rows staged per tile
#define SW_ROWS 8               // query rows (warps) per block

template <int DV>
__global__ void __launch_bounds__(256)
sw_kernel(const float* __restrict__ Q, const float* __restrict__ K,
          const float* __restrict__ V, float* __restrict__ out,
          int Hq, int Hkv, int S, int w, float cap, float scale) {
    constexpr int D = DV;
    constexpr int JMAX = (D + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h = blockIdx.y;                // query head
    const int g = h / (Hq / Hkv);
    const int i0 = blockIdx.x * SW_ROWS;     // first query row of the block
    const int i = i0 + warp;                 // this warp's query row
    const int row_lo = max(0, i0 - w + 1);   // block's earliest needed key
    const int row_hi = min(S - 1, i0 + SW_ROWS - 1);
    const float* q = Q + ((size_t)h * S + i) * D;
    extern __shared__ float sw_smem[];       // [K tile][V tile][scores SW_ROWS][SW_TILE]
    float* s_k = sw_smem;
    float* s_v = s_k + SW_TILE * D;
    float* s_sc = s_v + SW_TILE * D;         // [SW_ROWS][SW_TILE] per-warp score rows
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    const bool row_ok = (i < S);
    const int wlo = max(0, i - w + 1);       // this row's window start
    for (int t0 = row_lo; t0 <= row_hi; t0 += SW_TILE) {
        const int tn = min(SW_TILE, row_hi - t0 + 1);
        // cooperative staging: all 8 warps stage the tile's KV rows
        for (int idx = threadIdx.x; idx < tn * D; idx += 256) {
            int r = idx / D, c = idx % D;
            size_t off = ((size_t)g * S + t0 + r) * D + c;
            s_k[r * D + c] = K[off];
            s_v[r * D + c] = V[off];
        }
        __syncthreads();
        if (row_ok) {
            // this row's visible range within the tile
            const int lo = max(t0, wlo);
            const int hi = min(t0 + tn - 1, i);
            if (lo <= hi) {
                float mn = m;
                for (int r = lo; r <= hi; r++) {
                    float part = 0.f;
                    for (int c = lane; c < D; c += 32) part += q[c] * s_k[(r - t0) * D + c];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        part += __shfl_xor_sync(0xffffffffu, part, off);
                    // softcap: cap·tanh(dot/(√d·cap)) — scale BEFORE the cap
                    float sc = cap * tanhf(part * scale / cap);
                    s_sc[(i - i0) * SW_TILE + (r - t0)] = sc;
                    mn = fmaxf(mn, sc);
                }
                float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
                #pragma unroll
                for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
                Lacc *= r_old;
                for (int r = lo; r <= hi; r++) {
                    float e = __expf(s_sc[(i - i0) * SW_TILE + (r - t0)] - mn);
                    Lacc += e;
                    #pragma unroll
                    for (int j = 0; j < JMAX; j++) {
                        int c = j * 32 + lane;
                        if (c < D) acc[j] += e * s_v[(r - t0) * D + c];
                    }
                }
                m = mn;
            }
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


// GQA-shared variant: block covers G query heads (one KV head) × 8 rows —
// G·8 warps; the KV tile is staged once for all of them (G× less K/V traffic).
// Requires G ≤ 8 (≤ 2048 threads at G=8... G=8 → 2048 threads over limit;
// cap G ≤ 4 → 1024 threads). Dispatch guards.
template <int DV, int G>
__global__ void __launch_bounds__(G * SW_ROWS * 32)
sw_kernelG(const float* __restrict__ Q, const float* __restrict__ K,
           const float* __restrict__ V, float* __restrict__ out,
           int Hq, int Hkv, int S, int w, float cap, float scale) {
    constexpr int D = DV;
    constexpr int JMAX = (D + 31) / 32;
    constexpr int NW = G * SW_ROWS;              // warps per block
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = blockIdx.y;                    // KV head
    const int i0 = blockIdx.x * SW_ROWS;         // first query row
    const int warp_row = warp % SW_ROWS;         // row within the 8-row chunk
    const int warp_h = warp / SW_ROWS;           // query head within the group
    const int h = g * G + warp_h;
    const int i = i0 + warp_row;
    const int row_lo = max(0, i0 - w + 1);
    const int row_hi = min(S - 1, i0 + SW_ROWS - 1);
    const float* q = Q + ((size_t)h * S + i) * D;
    extern __shared__ float sw_smem[];           // [K tile][V tile][scores NW][SW_TILE]
    float* s_k = sw_smem;
    float* s_v = s_k + SW_TILE * D;
    float* s_sc = s_v + SW_TILE * D;             // [warp][SW_TILE] per-warp scores
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    const bool row_ok = (i < S) && (h < Hq);
    const int wlo = max(0, i - w + 1);
    for (int t0 = row_lo; t0 <= row_hi; t0 += SW_TILE) {
        const int tn = min(SW_TILE, row_hi - t0 + 1);
        for (int idx = threadIdx.x; idx < tn * D; idx += NW * 32) {
            int r = idx / D, c = idx % D;
            size_t off = ((size_t)g * S + t0 + r) * D + c;
            s_k[r * D + c] = K[off];
            s_v[r * D + c] = V[off];
        }
        __syncthreads();
        if (row_ok) {
            const int lo = max(t0, wlo);
            const int hi = min(t0 + tn - 1, i);
            if (lo <= hi) {
                float mn = m;
                for (int r = lo; r <= hi; r++) {
                    float part = 0.f;
                    for (int c = lane; c < D; c += 32) part += q[c] * s_k[(r - t0) * D + c];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        part += __shfl_xor_sync(0xffffffffu, part, off);
                    float sc = cap * tanhf(part * scale / cap);
                    s_sc[warp * SW_TILE + (r - t0)] = sc;
                    mn = fmaxf(mn, sc);
                }
                float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
                #pragma unroll
                for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
                Lacc *= r_old;
                for (int r = lo; r <= hi; r++) {
                    float e = __expf(s_sc[warp * SW_TILE + (r - t0)] - mn);
                    Lacc += e;
                    #pragma unroll
                    for (int j = 0; j < JMAX; j++) {
                        int c = j * 32 + lane;
                        if (c < D) acc[j] += e * s_v[(r - t0) * D + c];
                    }
                }
                m = mn;
            }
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

// Arch-neutral CUDA-core fallback, factored out of solve() by round 21 so the
// sm_121 file can gate d==64 to its 3xTF32 tensor flash. Each solution_sm*.cu
// defines solve() itself and dispatches.
void sw_cuda_core_solve(const float* Q, const float* K, const float* V, float* output,
                        int num_q_heads, int num_kv_heads, int seq_len, int head_dim,
                        int window_size, float softcap, float scale) {
    int group = num_q_heads / num_kv_heads;
    if ((group == 2 || group == 4) && head_dim <= 128) {
        dim3 gridG((seq_len + SW_ROWS - 1) / SW_ROWS, num_kv_heads);
        int nth = group * SW_ROWS * 32;
        size_t smemG = ((size_t)2 * SW_TILE * head_dim + group * SW_ROWS * SW_TILE) * 4;
        static bool attrG = false;
        if (!attrG) {
            cudaFuncSetAttribute(sw_kernelG<128, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 96 * 1024);
            cudaFuncSetAttribute(sw_kernelG<128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 96 * 1024);
            cudaFuncSetAttribute(sw_kernelG<64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 96 * 1024);
            cudaFuncSetAttribute(sw_kernelG<64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 96 * 1024);
            attrG = true;
        }
        auto launchG = [&](auto k) { k<<<gridG, nth, smemG>>>(Q, K, V, output, num_q_heads,
                                       num_kv_heads, seq_len, window_size, softcap, scale); };
        if (group == 4) {
            switch (head_dim) {
            case 2: launchG(sw_kernelG<2, 4>); break;
            case 4: launchG(sw_kernelG<4, 4>); break;
            case 8: launchG(sw_kernelG<8, 4>); break;
            case 16: launchG(sw_kernelG<16, 4>); break;
            case 32: launchG(sw_kernelG<32, 4>); break;
            case 64: launchG(sw_kernelG<64, 4>); break;
            default: launchG(sw_kernelG<128, 4>); break;
            }
        } else {
            switch (head_dim) {
            case 2: launchG(sw_kernelG<2, 2>); break;
            case 4: launchG(sw_kernelG<4, 2>); break;
            case 8: launchG(sw_kernelG<8, 2>); break;
            case 16: launchG(sw_kernelG<16, 2>); break;
            case 32: launchG(sw_kernelG<32, 2>); break;
            case 64: launchG(sw_kernelG<64, 2>); break;
            default: launchG(sw_kernelG<128, 2>); break;
            }
        }
        cudaDeviceSynchronize();
        return;
    }
    dim3 grid((seq_len + SW_ROWS - 1) / SW_ROWS, num_q_heads);
    size_t smem = ((size_t)2 * SW_TILE * head_dim + SW_ROWS * SW_TILE) * 4;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(sw_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             96 * 1024);
        cudaFuncSetAttribute(sw_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             96 * 1024);
        cudaFuncSetAttribute(sw_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             96 * 1024);
        attr_set = true;
    }
    switch (head_dim) {
        case 2:   sw_kernel<2><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
        case 4:   sw_kernel<4><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
        case 8:   sw_kernel<8><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
        case 16:  sw_kernel<16><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
        case 32:  sw_kernel<32><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
        case 64:  sw_kernel<64><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
        case 128: sw_kernel<128><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
        default:  sw_kernel<128><<<grid, 256, smem>>>(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, window_size, softcap, scale); break;
    }
    cudaDeviceSynchronize();
}
