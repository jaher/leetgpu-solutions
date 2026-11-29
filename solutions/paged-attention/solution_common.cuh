// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Paged KV-Cache Attention (LeetGPU #86), decode step:
//   Q (batch, heads, D); K_cache/V_cache (num_blocks, block_size, heads, D)
//   block_table (batch, max_blocks): logical block -> physical block
//   context_lens (batch,): valid tokens per sequence
// per (batch, head): scores over the context's tokens via the block table,
// softmax (masked beyond context_len), weighted V sum. Perf: batch=8,
// 32 heads, D=128, block_size=16, ctx=2048. tol 1e-4.
//
// Design: one warp per (batch, head). Walk the context in block_size
// chunks via the block table (physical block gather); two passes over the
// context (scores+max/sum, then V weighted sum re-reading scores from a
// per-warp register/scratch... context up to 2048 scores = 8KB per warp —
// keep them in global scratch indexed by warp slot to avoid smem pressure;
// simpler: ONLINE softmax over tokens (T36) with per-lane D-elems like
// GQA. Single pass, no scratch at all.
__global__ void paged_attn_kernel(const float* Q, const float* K_cache, const float* V_cache,
                                  const int* block_table, const int* context_lens, float* output,
                                  int batch, int heads, int D, int block_size,
                                  int max_blocks, float scale) {
    int lane = threadIdx.x & 31;
    int elems = (D + 31) / 32;
    long long idx = (long long)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    long long total = (long long)batch * heads;
    long long stride = (long long)gridDim.x * (blockDim.x / 32);

    for (; idx < total; idx += stride) {
        int b = idx / heads;
        int h = idx % heads;
        const float* q = Q + idx * D;
        int ctx = context_lens[b];
        const int* table = block_table + (size_t)b * max_blocks;

        float acc[16];
        float mx = -INFINITY;
        float sum = 0.0f;
        for (int e = 0; e < elems; e++) acc[e] = 0.0f;

        int n = 0;
        while (n < ctx) {
            int logical_block = n / block_size;
            int phys = table[logical_block];
            int tokens_this_block = min(block_size, ctx - n);
            for (int t = 0; t < tokens_this_block; t++, n++) {
                // token position n, physical block phys, offset within block
                // K_cache layout: (num_blocks, block_size, heads, D)
                size_t base = ((size_t)phys * block_size + t) * heads * D + (size_t)h * D;
                const float* k = K_cache + base;
                float part = 0.0f;
                for (int i = lane; i < D; i += 32) part += q[i] * k[i];
                for (int off = 16; off > 0; off >>= 1)
                    part += __shfl_down_sync(0xffffffffu, part, off);
                float score = __shfl_sync(0xffffffffu, part, 0) * scale;

                float new_mx = fmaxf(mx, score);
                float rescale = __expf(mx - new_mx);
                float p = __expf(score - new_mx);
                const float* v = V_cache + base;
                for (int e = 0; e < elems; e++) {
                    int i = e * 32 + lane;
                    if (i < D) acc[e] = acc[e] * rescale + p * v[i];
                }
                sum = sum * rescale + p;
                mx = new_mx;
            }
        }
        for (int e = 0; e < elems; e++) {
            int i = e * 32 + lane;
            if (i < D) output[idx * D + i] = acc[e] / sum;
        }
    }
}

// Q, K_cache, V_cache, block_table, context_lens, output are device pointers
extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, float* output,
                      int batch_size, int num_heads, int head_dim, int block_size,
                      int max_blocks_per_seq) {
    float scale = 1.0f / sqrtf((float)head_dim);
    long long total = (long long)batch_size * num_heads;
    int warps_per_block = 4;
    long long warps = (total + 31) / 32;
    long long blocks = (warps + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535;
    if (blocks < 1) blocks = 1;
    paged_attn_kernel<<<(int)blocks, warps_per_block * 32>>>(Q, K_cache, V_cache, block_table,
                                                             context_lens, output, batch_size,
                                                             num_heads, head_dim, block_size,
                                                             max_blocks_per_seq, scale);
    cudaDeviceSynchronize();
}
