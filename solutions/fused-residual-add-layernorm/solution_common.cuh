// Fused residual add + LayerNorm with saved statistics (LeetGPU #143, hard):
// h = x + residual (saved to residual_out), biased mean/variance, rstd, and
// y = (h - mu)*rstd*gamma + beta, all in one pass per row. eps in [1e-6, 1].
// The statement warns "rows may have a large mean relative to their spread"
// — the variance MUST be computed about the mean (two-pass), never as
// E[h^2] - mu^2 (the catastrophic-cancellation form).
// Perf shape N=16384, C=4096.
//
// Design: one block per row (256 threads), h staged in dynamic smem (C*4
// bytes, opt-in to 96KB — covers C up to 24576). Pass 1: h = x+residual
// staged + fp64 mean. Pass 2: fp64 variance about the mean. Then rstd,
// residual_out write, and the y epilogue with gamma/beta. mean/rstd stored
// as fp32 outputs (the statement's dtype).
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void __launch_bounds__(256)
frn_kernel(const float* __restrict__ x, const float* __restrict__ res,
           const float* __restrict__ gamma, const float* __restrict__ beta,
           float* __restrict__ y, float* __restrict__ residual_out,
           float* __restrict__ mean, float* __restrict__ rstd,
           int N, int C, float eps) {
    extern __shared__ float s_row[];
    int row = blockIdx.x;
    if (row >= N) return;
    const float* xr = x + (size_t)row * C;
    const float* rr = res + (size_t)row * C;
    int tid = threadIdx.x;
    double part = 0.0;
    for (int j = tid; j < C; j += blockDim.x) {
        float h = xr[j] + rr[j];
        s_row[j] = h;
        part += (double)h;
    }
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, (double)part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[0] = t / (double)C;
    }
    __syncthreads();
    double mu = s_red[0];
    // variance about the mean (never E[h^2]-mu^2 — cancellation)
    double part2 = 0.0;
    for (int j = tid; j < C; j += blockDim.x) {
        double dd = (double)s_row[j] - mu;
        part2 += dd * dd;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part2 += __shfl_xor_sync(0xffffffffu, (double)part2, off);
    if (lane == 0) s_red[warp] = part2;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        double var = t / (double)C;   // biased
        mean[row] = (float)mu;
        rstd[row] = (float)(1.0 / sqrt(var + (double)eps));
    }
    __syncthreads();
    float r = rstd[row];
    float* yrow = y + (size_t)row * C;
    float* hrow = residual_out + (size_t)row * C;
    for (int j = tid; j < C; j += blockDim.x) {
        hrow[j] = s_row[j];
        yrow[j] = (float)(((double)s_row[j] - mu) * (double)r) * gamma[j] + beta[j];
    }
}

// x, residual, gamma, beta, y, residual_out, mean, rstd are device pointers
extern "C" void solve(const float* x, const float* residual, const float* gamma,
                      const float* beta, float* y, float* residual_out,
                      float* mean, float* rstd, int N, int C, float eps) {
    size_t smem = (size_t)C * 4;
    if (smem > 48 * 1024)
        cudaFuncSetAttribute(frn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    frn_kernel<<<N, 256, smem>>>(x, residual, gamma, beta, y, residual_out,
                                 mean, rstd, N, C, eps);
    cudaDeviceSynchronize();
}
