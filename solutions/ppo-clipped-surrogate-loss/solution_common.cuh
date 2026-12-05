// PPO clipped surrogate loss (LeetGPU #107, medium): per token,
// r = exp(logpi - logpi_old); L = min(r*A, clip(r, 1-eps, 1+eps)*A);
// output = -mean(L) over B*S. Pure elementwise reduction — one kernel with
// per-block partial sums (fp64 accumulators) + a tiny second-stage reduce.
// Perf shape B*S = 4.19M elements (streaming, 50 MB total).
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void __launch_bounds__(256)
ppo_partial_kernel(const float* __restrict__ adv, const float* __restrict__ log_pi,
                   const float* __restrict__ log_pi_old,
                   double* __restrict__ partials, float clip_eps, long long n) {
    __shared__ double s_red[32];
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double p = 0.0;
    if (i < n) {
        float a = adv[i];
        float r = __expf(log_pi[i] - log_pi_old[i]);
        float rc = fminf(1.0f + clip_eps, fmaxf(1.0f - clip_eps, r));
        float L = fminf(r * a, rc * a);
        p = (double)L;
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

__global__ void ppo_final_kernel(const double* __restrict__ partials,
                                 float* __restrict__ out, int npartial,
                                 double inv_n) {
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
        out[0] = (float)(-tt * inv_n);
    }
}

// advantages, log_pi, log_pi_old, output are device pointers
extern "C" void solve(const float* advantages, const float* log_pi,
                      const float* log_pi_old, float* output, float clip_eps,
                      int B, int S) {
    long long n = (long long)B * S;
    int blocks = (int)((n + 255) / 256);
    // partials cached across calls (workspace-caching pattern)
    static double* partials = nullptr;
    static size_t cap = 0;
    size_t need = (size_t)blocks * 8;
    if (cap < need) {
        if (partials) cudaFree(partials);
        cudaMalloc(&partials, need);
        cap = need;
    }
    ppo_partial_kernel<<<blocks, 256>>>(advantages, log_pi, log_pi_old, partials,
                                        clip_eps, n);
    ppo_final_kernel<<<1, 256>>>(partials, output, blocks, 1.0 / (double)n);
    cudaDeviceSynchronize();
}
