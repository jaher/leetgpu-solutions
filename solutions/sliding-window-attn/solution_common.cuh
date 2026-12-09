// Sliding window self-attention (LeetGPU #59, hard): single-head SDPA where
// query i attends only to keys [i-w, i+w] (clamped to [0, M)), window_size
// w <= 32 (window up to 65 keys), d <= 128. Perf shape M=5000, sampled [-1,1].
//
// Design: one block per row (256 threads). The row's window is staged into
// dynamic smem (K and V windows: 65*128*4B each = 33KB -> 66KB total, opt-in
// above the 48KB default; GB10 cap 96KB). Three phases per block:
//   1. stage the (clamped) K/V windows coalesced (window span <= 65 rows).
//   2. scores: thread per key, d-length dot against the query row (read once
//      into registers/smem by all threads via broadcast).
//   3. online-free softmax (window fits: max/sum two passes over <= 65 keys)
//      and the weighted V accumulation: thread per DIM, looping the <= 65
//      keys (coalesced V reads from smem).
// The window per row is at most 65 keys; at w=1 it is 3. No online softmax
// needed — the whole window fits in smem.
#include <cuda_runtime.h>
#include <math_constants.h>

#define SW_MAX_KEYS 65   // 2*32 + 1

__global__ void __launch_bounds__(256)
sw_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
               const float* __restrict__ V, float* __restrict__ O,
               int M, int d, int w) {
    extern __shared__ float dyn[];
    float* sK = dyn;                     // [keys][d]
    float* sV = dyn + SW_MAX_KEYS * d;   // [keys][d]
    int m = blockIdx.x;
    if (m >= M) return;
    int lo = max(0, m - w);
    int hi = min(M - 1, m + w);
    int nkeys = hi - lo + 1;

    // stage K/V windows
    for (int idx = threadIdx.x; idx < nkeys * d; idx += blockDim.x) {
        int r = idx / d, c = idx % d;
        sK[r * d + c] = K[(size_t)(lo + r) * d + c];
        sV[r * d + c] = V[(size_t)(lo + r) * d + c];
    }
    // stage the query row for broadcast reads
    float* sQ = dyn + 2 * SW_MAX_KEYS * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) sQ[c] = Q[(size_t)m * d + c];
    __syncthreads();

    // scores: thread per key
    float sc[SW_MAX_KEYS];
    for (int j = threadIdx.x; j < nkeys; j += blockDim.x) {
        float part = 0.0f;
        const float* kr = sK + j * d;
        for (int c = 0; c < d; c++) part += sQ[c] * kr[c];
        sc[j] = part * rsqrtf((float)d);
    }
    // max over keys (threads strided; block reduce with per-thread arrays —
    // each thread reduces ITS OWN scores first, then block-max)
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < nkeys; j += blockDim.x) mx = fmaxf(mx, sc[j]);
    __shared__ float s_red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = -INFINITY;
        for (int wq = 0; wq < (blockDim.x + 31) / 32; wq++) t = fmaxf(t, s_red[wq]);
        s_red[0] = t;
    }
    __syncthreads();
    mx = s_red[0];
    // exp + block sum
    float L = 0.0f;
    for (int j = threadIdx.x; j < nkeys; j += blockDim.x) {
        sc[j] = __expf(sc[j] - mx);
        L += sc[j];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) L += __shfl_xor_sync(0xffffffffu, L, off);
    if (lane == 0) s_red[warp] = L;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int wq = 0; wq < (blockDim.x + 31) / 32; wq++) t += s_red[wq];
        s_red[0] = t;
    }
    __syncthreads();
    float invL = 1.0f / s_red[0];
    // weighted V sum: thread per dim, loop keys. The exp weights live in
    // thread-local sc[] distributed across threads by the strided loop, so
    // publish them to smem first (sW region sits after sQ in the layout).
    float* sW = dyn + 2 * SW_MAX_KEYS * d + d;
    for (int j = threadIdx.x; j < nkeys; j += blockDim.x)
        sW[j] = sc[j] * invL;
    __syncthreads();
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nkeys; j++)
            acc += sW[j] * sV[j * d + c];
        O[(size_t)m * d + c] = acc;
    }
}

// Arch-neutral CUDA-core fallback, factored out of solve() by round 21 so
// the sm_121 file can gate d==128 to its 3xTF32 tensor flash. Each
// solution_sm*.cu defines solve() itself and dispatches.
void swa_cuda_core_solve(const float* Q, const float* K, const float* V,
                         float* output, int M, int d, int window_size) {
    size_t smem = (size_t)(2 * SW_MAX_KEYS * d + d + SW_MAX_KEYS) * 4;
    if (smem > 48 * 1024)
        cudaFuncSetAttribute(sw_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    sw_attn_kernel<<<M, 256, smem>>>(Q, K, V, output, M, d, window_size);
    cudaDeviceSynchronize();
}
