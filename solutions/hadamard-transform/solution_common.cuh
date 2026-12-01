// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Hadamard Transform (LeetGPU #103): fast Walsh-Hadamard per row, result
// divided by sqrt(N). input/output (B, N), N a power of 2. tol 1e-4.
// Perf: B=8192, N=4096.
//
// Design: block per row; the row is staged into shared memory once
// (float4 loads when N%4==0), the log2(N) butterfly passes run entirely
// in smem (in-place), then scaled and written back (float4). Global
// traffic = one read + one write of the row; all intermediate passes are
// smem-resident. T59 note: the float4 staging (and output store) address
// rows as base + row*N — for N % 4 != 0 every row base is misaligned and
// float4 row loads would fault, so N % 4 != 0 takes the scalar kernel as
// an ALIGNMENT FALLBACK (same class as a misaligned-range subarray sum):
// the butterfly itself never vectorizes (smem-resident, scalar sx[j]
// indexing either way), and the perf shapes N=4096/2048 always take the
// float4 staging path.
__global__ void hadamard_f4_kernel(const float* __restrict__ input, float* __restrict__ output,
                                   int B, int N) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    if (row >= B) return;
    const float4* in4 = (const float4*)(input + (size_t)row * N);
    float4* sx4 = (float4*)sx;
    int n4 = N / 4;
    for (int j = threadIdx.x; j < n4; j += blockDim.x) sx4[j] = in4[j];
    __syncthreads();
    for (int h = 1; h < N; h <<= 1) {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            int blk = (j / (2 * h)) * (2 * h);
            int off = j % (2 * h);
            if (off < h) {
                float a = sx[blk + off];
                float b = sx[blk + off + h];
                sx[blk + off] = a + b;
                sx[blk + off + h] = a - b;
            }
        }
        __syncthreads();
    }
    float scale = rsqrtf((float)N);
    float4* out4 = (float4*)(output + (size_t)row * N);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        float4 v = sx4[j];
        out4[j] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
}

__global__ void hadamard_scalar_kernel(const float* __restrict__ input, float* __restrict__ output,
                                       int B, int N) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    if (row >= B) return;
    const float* in = input + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) sx[j] = in[j];
    __syncthreads();
    for (int h = 1; h < N; h <<= 1) {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            int blk = (j / (2 * h)) * (2 * h);
            int off = j % (2 * h);
            if (off < h) {
                float a = sx[blk + off];
                float b = sx[blk + off + h];
                sx[blk + off] = a + b;
                sx[blk + off + h] = a - b;
            }
        }
        __syncthreads();
    }
    float scale = rsqrtf((float)N);
    float* out = output + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) out[j] = sx[j] * scale;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int B, int N) {
    size_t smem = (size_t)N * sizeof(float);
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(hadamard_f4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        cudaFuncSetAttribute(hadamard_scalar_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
    }
    if (N % 4 == 0) {
        hadamard_f4_kernel<<<B, 256, smem>>>(input, output, B, N);
    } else {
        hadamard_scalar_kernel<<<B, 256, smem>>>(input, output, B, N);
    }
    cudaDeviceSynchronize();
}
