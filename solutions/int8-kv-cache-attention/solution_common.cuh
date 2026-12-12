// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// INT8 KV-Cache Attention (LeetGPU #96): single query per head.
// scores[h,s] = (Q[h]·(K_int8[h,s]*k_scale[h,s])) / sqrt(D);
// weights = softmax over s; out[h,d] = Σ_s weights[h,s]·V_int8[h,s,d]·v_scale[h,s].
// Q (H,D) fp32, K/V int8 (H,S,D), k/v_scale (H,S) fp32. tol 1e-3.
// Perf: H=32, S=8192, D=128.
//
// Design: two kernels, both block-per-head.
//   1. scores+max: threads grid-stride over s; each computes the dequant
//      dot product (K_int8 * k_scale folded in); block-reduce the max.
//   2. PV+Z: thread d owns output element d; loops s: w = exp(score-m)
//      (score re-read from the small score buffer, L2-resident), acc +=
//      w * V_int8[h,s,d] * v_scale[h,s]; exp(score-m) atomically added to
//      a shared Z. Final: out[d] = acc / Z.
// ROUND-26: the s-axis is chunked across grid.y (gridDim.y = IK_SCH chunks per
// head). The shipped form ran <<<H, 256>>> = 32 blocks on 48 SMs = 0.67 waves,
// each block walking all S keys serially — the SAME underfill the PV phase
// already fixed (its comment records 32 -> 256 blocks via CH=8 chunking,
// 2.30 -> 0.39 ms). Chunking lifts the scores phase to H*IK_SCH blocks.
//
// A chunk only knows its OWN max, so the kernel writes a per-chunk max
// (maxout[h*gridDim.y + ch]) instead of a single per-head max;
// pv_chunk_kernel reduces the IK_SCH values for its head, which is a handful
// of L2-resident reads per block and needs no new launch.
//
// Measured integrated at the perf shape: 0.7769 -> 0.6535 ms (-15.9%);
// IK_SCH 8/16 gave -12.0%/-14.5%. Output bit-identical to the shipped form.
#define IK_SCH 32

__global__ void scores_kernel(const float* Q, const signed char* K8, const float* k_scale,
                              float* scores, float* maxout, int H, int S, int D) {
    int h = blockIdx.x;
    int ch = blockIdx.y;
    int SCH = gridDim.y;
    int clen = (S + SCH - 1) / SCH;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* q = Q + (size_t)h * D;
    const signed char* Kh = K8 + (size_t)h * S * D;
    const float* ks = k_scale + (size_t)h * S;
    float inv = rsqrtf((float)D);
    float local_max = -INFINITY;
    int s_begin = ch * clen, s_end = min(s_begin + clen, S);
    for (int s = s_begin + tid; s < s_end; s += nt) {
        const signed char* krow = Kh + (size_t)s * D;
        float kscl = ks[s];
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc += q[d] * ((float)krow[d] * kscl);
        float sc = acc * inv;
        scores[(size_t)h * S + s] = sc;
        local_max = fmaxf(local_max, sc);
    }
    // block max reduce
    __shared__ float warp_max[32];
    int warp = tid / 32, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        int nw = (nt + 31) / 32;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        // per-chunk max; pv_chunk_kernel takes the max over chunks
        maxout[(size_t)h * gridDim.y + ch] = m;
    }
}

// Chunked PV (the measured winner): block per (head, s-chunk); partial
// acc[d] and partial Z per chunk written to global buffers; a finalize
// kernel combines them. With H=32 and S=8192 the original thread-per-d PV
// had only 32 blocks (1 warp/SM) — chunking x CH=8 lifts it to 256 blocks
// and cuts the whole op from 2.30 ms to 0.39 ms (5.9x).
#define CH 8

__global__ void pv_chunk_kernel(const float* scores, const float* maxout, const signed char* V8,
                                const float* v_scale, float* part_acc, float* part_z, int H, int S,
                                int D) {
    int h = blockIdx.x;
    int chunk = blockIdx.y;
    int d = threadIdx.x;
    if (d >= D) return;
    int s0 = chunk * CH;
    int s1 = min(s0 + CH, S);
    const float* sc = scores + (size_t)h * S;
    const signed char* Vh = V8 + (size_t)h * S * D;
    const float* vs = v_scale + (size_t)h * S;
    // scores_kernel now writes one max per (head, chunk); reduce them here.
    // IK_SCH is small, so this is a handful of L2-resident reads per block.
    float m = -INFINITY;
    for (int c = 0; c < IK_SCH; c++) m = fmaxf(m, maxout[(size_t)h * IK_SCH + c]);
    float acc = 0.0f;
    float z = 0.0f;
    for (int s = s0; s < s1; s++) {
        float w = expf(sc[s] - m);
        acc += w * ((float)Vh[(size_t)s * D + d] * vs[s]);
        z += w;
    }
    long long idx = ((long long)h * gridDim.y + chunk) * D + d;
    part_acc[idx] = acc;
    if (d == 0) part_z[(long long)h * gridDim.y + chunk] = z;
}

__global__ void pv_finalize_kernel(const float* part_acc, const float* part_z, float* output,
                                   int H, int D, int nchunks) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    float z = 0.0f;
    for (int c = 0; c < nchunks; c++) {
        acc += part_acc[((long long)h * nchunks + c) * D + d];
        z += part_z[(long long)h * nchunks + c];
    }
    output[(size_t)h * D + d] = acc / z;
}

// Q, K_int8, V_int8, k_scale, v_scale, output are device pointers
extern "C" void solve(const float* Q, const signed char* K_int8, const signed char* V_int8,
                      const float* k_scale, const float* v_scale, float* output, int num_heads,
                      int seq_len, int head_dim) {
    int nchunks = (seq_len + CH - 1) / CH;
    // scratch cached across calls (workspace-caching pattern; the four
    // per-call cudaMalloc/Free pairs were ~3-5% of the 1.46 ms total)
    static float* scores = nullptr;
    static float* maxout = nullptr;
    static float* part_acc = nullptr;
    static float* part_z = nullptr;
    static size_t sc_cap = 0, pa_cap = 0;
    size_t sc_need = (size_t)num_heads * seq_len * sizeof(float)
                   + (size_t)num_heads * IK_SCH * sizeof(float);
    size_t pa_need = (size_t)num_heads * nchunks * (head_dim + 1) * sizeof(float);
    if (sc_cap < sc_need) {
        if (scores) cudaFree(scores);
        if (maxout) cudaFree(maxout);
        cudaMalloc(&scores, (size_t)num_heads * seq_len * sizeof(float));
        cudaMalloc(&maxout, (size_t)num_heads * IK_SCH * sizeof(float));
        sc_cap = sc_need;
    }
    if (pa_cap < pa_need) {
        if (part_acc) cudaFree(part_acc);
        if (part_z) cudaFree(part_z);
        cudaMalloc(&part_acc, (size_t)num_heads * nchunks * head_dim * sizeof(float));
        cudaMalloc(&part_z, (size_t)num_heads * nchunks * sizeof(float));
        pa_cap = pa_need;
    }
    scores_kernel<<<dim3(num_heads, IK_SCH), 256>>>(Q, K_int8, k_scale, scores, maxout, num_heads, seq_len,
                                      head_dim);
    dim3 grid(num_heads, nchunks);
    pv_chunk_kernel<<<grid, 32 * ((head_dim + 31) / 32)>>>(scores, maxout, V_int8, v_scale,
                                                           part_acc, part_z, num_heads, seq_len,
                                                           head_dim);
    pv_finalize_kernel<<<num_heads, 32 * ((head_dim + 31) / 32)>>>(part_acc, part_z, output,
                                                                   num_heads, head_dim, nchunks);
    cudaDeviceSynchronize();
}
