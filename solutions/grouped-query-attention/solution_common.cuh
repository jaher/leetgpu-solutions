// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Grouped Query Attention (LeetGPU #80): Q (num_q_heads, S, D), K/V
// (num_kv_heads, S, D), num_q_heads % num_kv_heads == 0. Query head h uses
// KV head h / (num_q/num_kv) (repeat_interleave semantics). Per head:
// attn = softmax(Q·Kᵀ/√D)·V, full (non-causal).
// Perf: 32 Q heads, 8 KV heads, S=1024, D=128.
//
// Design: ONLINE softmax (T36, FlashAttention-style) — one warp per
// (q_head, query position). The score row (S values) is never materialized:
// the warp sweeps keys once, cooperatively computing each score (D-split
// dot + shuffle reduce), and every lane keeps a running (max, sum,
// partial-output) for its D/32 output elements, rescaling on max updates.
// No S×S buffer at all.
__global__ void gqa_kernel(const float* Q, const float* K, const float* V, float* output,
                           int num_q, int num_kv, int S, int D, float scale) {
    int groups = num_q / num_kv;
    int lane = threadIdx.x & 31;
    // lane e covers output index e*32+lane; for D < 32 each lane owns at
    // most one element (i = lane, lanes >= D idle) and the write is guarded.
    int elems_per_lane = (D + 31) / 32;
    if (elems_per_lane > 16) elems_per_lane = 16;
    long long idx = (long long)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    long long total = (long long)num_q * S;
    long long stride = (long long)gridDim.x * (blockDim.x / 32);

    for (; idx < total; idx += stride) {
        int m = idx % S;
        int h = idx / S;
        int kv = h / groups;
        const float* q = Q + idx * D;
        const float* kbase = K + (size_t)kv * S * D;
        const float* vbase = V + (size_t)kv * S * D;
        float* out = output + idx * D;

        // per-lane running state
        float acc[16];  // elems_per_lane <= 16 for D <= 512
        float mx = -INFINITY;
        float sum = 0.0f;
        for (int e = 0; e < elems_per_lane; e++) acc[e] = 0.0f;

        for (int n = 0; n < S; n++) {
            // cooperative score: lane e covers q/eles... dot over D split by lane
            const float* k = kbase + (size_t)n * D;
            float part = 0.0f;
            for (int i = lane; i < D; i += 32) part += q[i] * k[i];
            for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
            float score = __shfl_sync(0xffffffffu, part, 0) * scale;

            float new_mx = fmaxf(mx, score);
            float rescale = __expf(mx - new_mx);
            float p = __expf(score - new_mx);
            for (int e = 0; e < elems_per_lane; e++) {
                int i = e * 32 + lane;
                if (i < D) acc[e] = acc[e] * rescale + p * vbase[(size_t)n * D + i];
            }
            sum = sum * rescale + p;
            mx = new_mx;
        }

        for (int e = 0; e < elems_per_lane; e++) {
            int i = e * 32 + lane;
            if (i < D) out[i] = acc[e] / sum;
        }
    }
}

// Q, K, V, output are device pointers.
// CUDA-core fallback entry point (renamed from solve by round 18 so the GB10
// solution_sm121.cu can layer the tensor path on top and delegate the rest).
static void gqa_cuda_core_solve(const float* Q, const float* K, const float* V, float* output,
                                int num_q_heads, int num_kv_heads, int seq_len, int head_dim) {
    float scale = 1.0f / sqrtf((float)head_dim);
    long long total = (long long)num_q_heads * seq_len;
    int warps_per_block = 4;
    long long warps = (total + 31) / 32;
    long long blocks = (warps + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535;
    gqa_kernel<<<(int)blocks, warps_per_block * 32>>>(Q, K, V, output, num_q_heads, num_kv_heads,
                                                      seq_len, head_dim, scale);
    cudaDeviceSynchronize();
}
