#include <cuda_runtime.h>
#include <math.h>

// Fused Residual Add and RMS Norm (LeetGPU #83): per row of (N, C),
//   z = x + residual;  rms = sqrt(mean(z²) + eps);  out = z / rms * weight
// weight is (C,). Perf: N=4096, C=4096 (LLaMA-7B hidden). tol 1e-5.
//
// Design: one warp per row (C=4096 → 128 elements per lane over 4 strided
// passes). Pass 1: z = x+residual computed and stored to out (reuse as the
// z buffer), accumulate Σz² via shuffle reduce; lane 0 computes inv_rms and
// broadcasts via shuffle. Pass 2: out[i] = z[i] * inv_rms * weight[i].
__global__ void fused_add_rmsnorm_kernel(const float* x, const float* residual,
                                         const float* weight, float* out, int N, int C,
                                         float eps) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    const float* xr = x + (size_t)row * C;
    const float* rr = residual + (size_t)row * C;
    float* orow = out + (size_t)row * C;

    float s2 = 0.0f;
    for (int i = lane; i < C; i += 32) {
        float z = xr[i] + rr[i];
        orow[i] = z;  // stash z in the output buffer
        s2 += z * z;
    }
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_down_sync(0xffffffffu, s2, off);
    s2 = __shfl_sync(0xffffffffu, s2, 0);
    float inv_rms = 1.0f / sqrtf(s2 / C + eps);

    for (int i = lane; i < C; i += 32) orow[i] = orow[i] * inv_rms * weight[i];
}

// x, residual, weight, out are device pointers
extern "C" void solve(const float* x, const float* residual, const float* weight, float* out,
                      int N, int C, float eps) {
    int warps_per_block = 8;
    long long warps = N;
    long long blocks = (warps + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535;
    fused_add_rmsnorm_kernel<<<(int)blocks, warps_per_block * 32>>>(x, residual, weight, out, N, C,
                                                                    eps);
    cudaDeviceSynchronize();
}
