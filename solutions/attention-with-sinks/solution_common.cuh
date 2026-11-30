// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Attention With Sinks (LeetGPU #112): causal attention with sink tokens
// and a sliding window. Query i attends to key j iff (j <= i) AND
// (j < num_sinks OR j >= i - window_size + 1). softmax over allowed keys,
// output = attn · V. Q/K/V/output (M, d) fp32. tol 1e-5.
// Perf: M=5000, d=128, num_sinks=4, window_size=1024.
//
// Design: warp per query row, online softmax over the allowed key range.
// Allowed keys per query i form TWO disjoint segments: sinks [0, ns) and
// the window [max(ns, i-ws+1), i]. Iterate sinks then window with the
// rescale trick. Lane owns d/32 accumulators (d <= 512).
#define WARP 32

__device__ __forceinline__ void fold_key(const float* __restrict__ krow,
                                         const float* __restrict__ vrow, const float* qv,
                                         float* acc, float* m, float* sum, int d, int lane,
                                         int dl, float inv_scale) {
    float part = 0.0f;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) part += qv[t] * __ldg(&krow[idx]);
    }
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    float score = __shfl_sync(0xffffffffu, part, 0) * inv_scale;
    float m2 = fmaxf(*m, score);
    float w_new = expf(score - m2);
    float scale_old = (*m == -INFINITY) ? 0.0f : expf(*m - m2);
    *sum = *sum * scale_old + w_new;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) acc[t] = acc[t] * scale_old + w_new * __ldg(&vrow[idx]);
    }
    *m = m2;
}

__global__ void sinks_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                  const float* __restrict__ V, float* __restrict__ output, int M,
                                  int d, int ns, int ws) {
    int block_rows = blockDim.x / WARP;
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    int i = blockIdx.x * block_rows + warp;
    if (i >= M) return;
    const float* qrow = Q + (size_t)i * d;
    int dl = (d + 31) / 32;
    if (dl > 16) dl = 16;
    float qv[16];
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        qv[t] = (idx < d) ? qrow[idx] : 0.0f;
    }
    float m = -INFINITY, sum = 0.0f;
    float acc[16];
    for (int t = 0; t < dl; t++) acc[t] = 0.0f;
    float inv_scale = rsqrtf((float)d);

    // segment 1: sinks [0, min(ns, i+1))
    int s1end = ns < i + 1 ? ns : i + 1;
    for (int j = 0; j < s1end; j++) {
        fold_key(K + (size_t)j * d, V + (size_t)j * d, qv, acc, &m, &sum, d, lane, dl,
                 inv_scale);
    }
    // segment 2: window [max(s1end, i-ws+1), i]
    int wstart = i - ws + 1;
    if (wstart < s1end) wstart = s1end;
    for (int j = wstart; j <= i; j++) {
        fold_key(K + (size_t)j * d, V + (size_t)j * d, qv, acc, &m, &sum, d, lane, dl,
                 inv_scale);
    }
    float inv = 1.0f / sum;
    float* orow = output + (size_t)i * d;
    for (int t = 0; t < dl; t++) {
        int idx = lane * dl + t;
        if (idx < d) orow[idx] = acc[t] * inv;
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int d,
                      int num_sinks, int window_size) {
    int rpb = 8;
    sinks_attn_kernel<<<(M + rpb - 1) / rpb, rpb * WARP>>>(Q, K, V, output, M, d, num_sinks,
                                                           window_size);
    cudaDeviceSynchronize();
}
