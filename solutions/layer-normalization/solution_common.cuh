// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Layer Normalization (LeetGPU #113): per row of (N, C): biased-variance
// layernorm with weight/beta affine. Y = w * (x - mean)/sqrt(var+eps) + b.
// tol 1e-4. Perf: N=65536, C=512.
//
// Design: block per row; the row staged in shared memory (C=512 -> 2KB),
// single-traversal sum/sumsq, rsqrtf(var+eps), affine from the smem copy.
// float4 staging when C%4==0 (231 GB/s vs 223 scalar). T59 note: rows
// have stride C, so for C % 4 != 0 every row base is misaligned and
// float4 row loads would fault — the scalar kernel is an ALIGNMENT
// FALLBACK (same class as a misaligned-range subarray sum), not an
// all-or-nothing downgrade: the perf shape C=512 always takes the float4
// path.
#define BLOCK 256

__global__ void ln_f4_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                             const float* __restrict__ bias, float* __restrict__ output, int C,
                             float eps) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    const float4* in4 = (const float4*)(input + (size_t)row * C);
    float4* s4 = (float4*)sx;
    int C4 = C / 4;
    for (int c = threadIdx.x; c < C4; c += BLOCK) s4[c] = in4[c];
    __syncthreads();
    float s = 0.0f, ss = 0.0f;
    for (int c = threadIdx.x; c < C4; c += BLOCK) {
        float4 v = s4[c];
        s += v.x + v.y + v.z + v.w;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0, tss = 0;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) {
            ts += ws[w];
            tss += wss[w];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / C;
    float inv_std = rsqrtf(wss[0] / C - mean * mean + eps);
    float4* o4 = (float4*)(output + (size_t)row * C);
    for (int c = threadIdx.x; c < C4; c += BLOCK) {
        float4 v = s4[c];
        int cc = c * 4;
        o4[c] = make_float4((v.x - mean) * inv_std * weight[cc] + bias[cc],
                            (v.y - mean) * inv_std * weight[cc + 1] + bias[cc + 1],
                            (v.z - mean) * inv_std * weight[cc + 2] + bias[cc + 2],
                            (v.w - mean) * inv_std * weight[cc + 3] + bias[cc + 3]);
    }
}

__global__ void ln_scalar_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                                 const float* __restrict__ bias, float* __restrict__ output, int C,
                                 float eps) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    const float* in = input + (size_t)row * C;
    for (int c = threadIdx.x; c < C; c += BLOCK) sx[c] = in[c];
    __syncthreads();
    float s = 0.0f, ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += BLOCK) {
        float v = sx[c];
        s += v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float ws[32], wss[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (lane == 0) {
        ws[warp] = s;
        wss[warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ts = 0, tss = 0;
        for (int w = 0; w < (BLOCK + 31) / 32; w++) {
            ts += ws[w];
            tss += wss[w];
        }
        ws[0] = ts;
        wss[0] = tss;
    }
    __syncthreads();
    float mean = ws[0] / C;
    float inv_std = rsqrtf(wss[0] / C - mean * mean + eps);
    float* out = output + (size_t)row * C;
    for (int c = threadIdx.x; c < C; c += BLOCK)
        out[c] = (sx[c] - mean) * inv_std * weight[c] + bias[c];
}

// input, weight, bias, output are device pointers
extern "C" void solve(const float* input, const float* weight, const float* bias, float* output,
                      int N, int C, float eps) {
    size_t smem = (size_t)C * sizeof(float);
    if (C % 4 == 0) {
        ln_f4_kernel<<<N, BLOCK, smem>>>(input, weight, bias, output, C, eps);
    } else {
        ln_scalar_kernel<<<N, BLOCK, smem>>>(input, weight, bias, output, C, eps);
    }
    cudaDeviceSynchronize();
}
