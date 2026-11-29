// Split-KV Attention Reduction (LeetGPU #128, medium): merge Flash-Decoding partial
// outputs across num_splits chunks with the log-sum-exp trick. Shapes:
// partial_out (S, H, D), partial_lse (S, H) -> output (H, D). Perf shape
// S=128, H=64, D=128 (2 MB read — the merge is tiny; correctness is the game:
// max-subtraction before exp, exact weighted average).
//
// Design: one block per head.
//   1. threads 0..S-1 load lse[s,h]; a two-level (warp shfl + smem) reduction gives
//      m_h = max_s lse and total = sum_s exp(lse - m_h), broadcast via smem.
//   2. one thread per d: output[h,d] = sum_s w_s * partial_out[s,h,d] / total with
//      w_s = exp(lse[s,h] - m_h) recomputed per split inside the loop (cheap vs the
//      load), consecutive d coalescing the (S,H,D) layout.
#include <cuda_runtime.h>

__global__ void __launch_bounds__(256)
merge_kernel(const float* __restrict__ partial_out, const float* __restrict__ partial_lse,
             float* __restrict__ output, int S, int H, int D) {
    __shared__ float s_red[32];
    __shared__ float s_max, s_total;
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    // 1. max over splits (S <= 256 = 8 warps max)
    float lse = -INFINITY;
    if (tid < S) lse = partial_lse[(size_t)tid * H + h];   // (S, H) layout
    float m = lse;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (lane == 0) s_red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (S + 31) / 32) ? s_red[lane] : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_max = v;
    }
    __syncthreads();
    float mh = s_max;
    // 2. total = sum exp(lse - mh); idle lanes contribute exp(-inf - mh) = 0.
    //    Guard: -INFINITY - finite mh = -inf, expf(-inf) = 0 ✓ no NaN (mh > -inf
    //    whenever S >= 1 and lse is finite).
    float w = (tid < S) ? __expf(lse - mh) : 0.0f;
    float t = w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        t += __shfl_xor_sync(0xffffffffu, t, off);
    if (lane == 0) s_red[warp] = t;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (S + 31) / 32) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_total = v;
    }
    __syncthreads();
    float total = s_total;
    // 3. one thread per d
    int d = tid;
    if (d >= D) return;
    float acc = 0.0f;
    for (int sp = 0; sp < S; sp++) {
        float ws = __expf(partial_lse[(size_t)sp * H + h] - mh);
        acc += ws * partial_out[((size_t)sp * H + h) * D + d];
    }
    output[(size_t)h * D + d] = acc / total;
}

// partial_out, partial_lse, output are device pointers
extern "C" void solve(const float* partial_out, const float* partial_lse, float* output,
                      int num_splits, int num_heads, int head_dim) {
    merge_kernel<<<num_heads, 256>>>(partial_out, partial_lse, output,
                                     num_splits, num_heads, head_dim);
    cudaDeviceSynchronize();
}
