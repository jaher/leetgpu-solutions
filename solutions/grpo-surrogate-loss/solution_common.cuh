// GRPO surrogate loss (LeetGPU #109, medium): per prompt b, advantage
// A[b,g] = (R[b,g]-mu_b)/(sigma_b + 1e-8) with POPULATION stats over the G
// rewards; per token [b,g,s]: L = min(r*A, clip(r,1-eps,1+eps)*A) - beta*K
// where r = exp(logpi - logpi_old) and K = exp(d) - d - 1 is the k3 KL
// sample estimator (d = log_ref - logpi). output = -mean over B*G*S.
// Perf shape B=64, G=16, S=4096 -> 4.19M tokens.
//
// Design: three kernels.
//   1. stats: one block per prompt (G <= 32 threads active): population
//      mean/var in fp64, A[b,g] written per response.
//   2. token partial: thread per token — r via __expf (domain +-16 per
//      statement), clip, min(r*A, rc*A), minus beta*K (d domain +-16),
//      fp64 accumulate, per-block partials.
//   3. final: single block folds, negates, scales by 1/(B*G*S).
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void __launch_bounds__(32)
grpo_stats_kernel(const float* __restrict__ rewards, double* __restrict__ adv,
                  int G) {
    int b = blockIdx.x;
    const float* R = rewards + (size_t)b * G;
    double mu = 0.0;
    for (int g = threadIdx.x; g < G; g += blockDim.x) mu += (double)R[g];
    // single warp reduce (G <= 32; blocks sized to G, min 1 warp)
    for (int off = 16; off > 0; off >>= 1)
        mu += __shfl_xor_sync(0xffffffffu, (double)mu, off);
    __shared__ double s_mu;
    if (threadIdx.x == 0) s_mu = mu / (double)G;
    __syncthreads();
    mu = s_mu;
    double var = 0.0;
    for (int g = threadIdx.x; g < G; g += blockDim.x) {
        double d = (double)R[g] - mu;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1)
        var += __shfl_xor_sync(0xffffffffu, (double)var, off);
    if (threadIdx.x == 0) {
        double sigma = sqrt(var / (double)G);   // POPULATION std (divide by G)
        for (int g = 0; g < G; g++)
            adv[(size_t)b * G + g] = ((double)R[g] - mu) / (sigma + 1e-8);
    }
}

__global__ void __launch_bounds__(256)
grpo_token_kernel(const double* __restrict__ adv, const float* __restrict__ log_pi,
                  const float* __restrict__ log_pi_old, const float* __restrict__ log_ref,
                  double* __restrict__ partials, float clip_eps, float beta,
                  int G, int S, long long n) {
    __shared__ double s_red[32];
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double p = 0.0;
    if (i < n) {
        // token i -> (b, g, s): layout [B, G, S]
        int g = (int)((i / S) % G);
        double A = adv[g + (i / (size_t)(G * S)) * G];
        float a = (float)A;
        float r = __expf(log_pi[i] - log_pi_old[i]);
        float rc = fminf(1.0f + clip_eps, fmaxf(1.0f - clip_eps, r));
        float L = fminf(r * a, rc * a);
        float d = log_ref[i] - log_pi[i];
        float K = __expf(d) - d - 1.0f;
        p = (double)L - (double)beta * (double)K;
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

__global__ void grpo_final_kernel(const double* __restrict__ partials,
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

// rewards, log_pi, log_pi_old, log_ref, output are device pointers
extern "C" void solve(const float* rewards, const float* log_pi,
                      const float* log_pi_old, const float* log_ref,
                      float* output, float clip_eps, float beta,
                      int B, int G, int S) {
    long long n = (long long)B * G * S;
    int blocks = (int)((n + 255) / 256);
    // adv + partials cached across calls (workspace-caching pattern; at
    // 0.26 ms total the two per-call cudaMalloc/Free pairs are a
    // measurable fraction)
    static double* adv = nullptr;
    static double* partials = nullptr;
    static size_t adv_cap = 0, part_cap = 0;
    size_t adv_need = (size_t)B * G * 8;
    size_t part_need = (size_t)blocks * 8;
    if (adv_cap < adv_need) {
        if (adv) cudaFree(adv);
        cudaMalloc(&adv, adv_need);
        adv_cap = adv_need;
    }
    if (part_cap < part_need) {
        if (partials) cudaFree(partials);
        cudaMalloc(&partials, part_need);
        part_cap = part_need;
    }
    grpo_stats_kernel<<<B, 32>>>(rewards, adv, G);
    grpo_token_kernel<<<blocks, 256>>>(adv, log_pi, log_pi_old, log_ref,
                                       partials, clip_eps, beta, G, S, n);
    grpo_final_kernel<<<1, 256>>>(partials, output, blocks, 1.0 / (double)n);
    cudaDeviceSynchronize();
}
