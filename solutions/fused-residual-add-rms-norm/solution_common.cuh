// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Fused Residual Add and RMS Norm (LeetGPU #83): per row of (N, C),
//   z = x + residual;  rms = sqrt(mean(z^2) + eps);  out = z / rms * weight
// weight is (C,). Perf: N=4096, C=4096 (LLaMA-7B hidden). tol 1e-5.
//
// Design: one warp per row. Pass 1: z = x+residual stored to out (z buffer),
// sum-of-squares via shuffle reduce; lane 0 computes inv_rms, broadcasts.
// Pass 2: out[i] = z[i] * inv_rms * weight[i].
// Vectorized: float4 loads/stores when C % 4 == 0 (every row base is then
// 16B-aligned) — each lane handles float4 groups lane-strided. T59 note:
// the gate is on C (not total) so vectors never span rows; for C % 4 != 0
// every row base row*C is misaligned and float4 row groups would fault —
// the scalar kernel is an ALIGNMENT FALLBACK (same class as a misaligned-
// range subarray sum), not an all-or-nothing downgrade: the perf shape
// C=4096 always takes the float4 path. (The rms-normalization
// misaligned-crash lesson.)
__global__ void fused_add_rmsnorm_f4_kernel(const float4* __restrict__ x4,
                                            const float4* __restrict__ r4,
                                            const float* __restrict__ weight,
                                            float4* __restrict__ out4, int N, int C,
                                            float eps) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    int c4 = C >> 2;
    const float4* xr = x4 + (size_t)row * c4;
    const float4* rr = r4 + (size_t)row * c4;
    float4* orow = out4 + (size_t)row * c4;

    float s2 = 0.0f;
    for (int i = lane; i < c4; i += 32) {
        float4 xv = xr[i], rv = rr[i];
        float4 z = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        orow[i] = z;
        s2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_down_sync(0xffffffffu, s2, off);
    s2 = __shfl_sync(0xffffffffu, s2, 0);
    float inv_rms = 1.0f / sqrtf(s2 / C + eps);

    for (int i = lane; i < c4; i += 32) {
        float4 z = orow[i];
        float4 w = *(const float4*)(weight + 4 * i);
        orow[i] = make_float4(z.x * inv_rms * w.x, z.y * inv_rms * w.y,
                              z.z * inv_rms * w.z, z.w * inv_rms * w.w);
    }
}

__global__ void fused_add_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ residual,
                                         const float* __restrict__ weight, float* __restrict__ out,
                                         int N, int C, float eps) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    const float* xr = x + (size_t)row * C;
    const float* rr = residual + (size_t)row * C;
    float* orow = out + (size_t)row * C;

    float s2 = 0.0f;
    for (int i = lane; i < C; i += 32) {
        float z = xr[i] + rr[i];
        orow[i] = z;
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
    bool aligned = ((((uintptr_t)x) % 16) == 0) && ((((uintptr_t)residual) % 16) == 0) &&
                   ((((uintptr_t)out) % 16) == 0) && ((((uintptr_t)weight) % 16) == 0);
    if (C % 4 == 0 && aligned) {
        fused_add_rmsnorm_f4_kernel<<<(int)blocks, warps_per_block * 32>>>(
            (const float4*)x, (const float4*)residual, weight, (float4*)out, N, C, eps);
    } else {
        fused_add_rmsnorm_kernel<<<(int)blocks, warps_per_block * 32>>>(x, residual, weight,
                                                                        out, N, C, eps);
    }
    cudaDeviceSynchronize();
}
