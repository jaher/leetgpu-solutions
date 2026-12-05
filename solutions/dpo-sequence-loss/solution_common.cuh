// DPO sequence loss (LeetGPU #108, medium): per batch entry,
// z_i = beta*((l+ - l-) - (l+_ref - l-_ref)); output = mean(softplus(-z_i)).
// Stable softplus: softplus(x) = log1p(exp(x)) for x <= 0, else x + log1p(exp(-x))
// (statement: "compute stably as softplus(-logits)"; logits here unbounded in
// practice — sequence logps reach +-hundreds).
// Two-kernel fp64 reduction (the #107 house pattern). Perf shape B=65536.
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void __launch_bounds__(256)
dpo_partial_kernel(const float* __restrict__ clp, const float* __restrict__ rlp,
                   const float* __restrict__ clrefp, const float* __restrict__ rlrefp,
                   double* __restrict__ partials, float beta, int n) {
    __shared__ double s_red[32];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double p = 0.0;
    if (i < n) {
        double dpi = (double)clp[i] - (double)rlp[i];
        double dref = (double)clrefp[i] - (double)rlrefp[i];
        double z = (double)beta * (dpi - dref);
        // softplus(-z), stable
        p = (z >= 0.0) ? log1p(exp(-z)) : (-z + log1p(exp(z)));
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, (double)p, off);
    if (lane == 0) s_red[warp] = p;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        partials[blockIdx.x] = t;
    }
}

__global__ void dpo_final_kernel(const double* __restrict__ partials,
                                 float* __restrict__ out, int npartial, double inv_n) {
    double t = 0.0;
    for (int i = threadIdx.x; i < npartial; i += blockDim.x) t += partials[i];
    __shared__ double s_red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, (double)t, off);
    if (lane == 0) s_red[warp] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tt = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) tt += s_red[w];
        out[0] = (float)(tt * inv_n);
    }
}

// chosen_logps, rejected_logps, chosen_ref_logps, rejected_ref_logps, output
// are device pointers
extern "C" void solve(const float* chosen_logps, const float* rejected_logps,
                      const float* chosen_ref_logps, const float* rejected_ref_logps,
                      float* output, float beta, int B) {
    int blocks = (B + 255) / 256;
    // partials workspace cached across calls (workspace-caching pattern;
    // at 0.06 ms total the per-call cudaMalloc/Free pair is a measurable
    // fraction)
    static double* partials = nullptr;
    static int cap = 0;
    if (cap < blocks) {
        if (partials) cudaFree(partials);
        cudaMalloc(&partials, (size_t)blocks * 8);
        cap = blocks;
    }
    dpo_partial_kernel<<<blocks, 256>>>(chosen_logps, rejected_logps,
                                        chosen_ref_logps, rejected_ref_logps,
                                        partials, beta, B);
    dpo_final_kernel<<<1, 256>>>(partials, output, blocks, 1.0 / (double)B);
    cudaDeviceSynchronize();
}
