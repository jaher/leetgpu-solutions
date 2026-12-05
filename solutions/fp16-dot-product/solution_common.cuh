// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// FP16 dot product (LeetGPU #58): result = fp16( sum_fp32( fp32(A[i]) * fp32(B[i]) ) ).
// fp32 accumulation (spec), fp16 output. N up to 100M (perf).
// Reduction skeleton: the fp32 dot-product winner (float4 over fp16 pairs =
// half2 loads, warp shuffle, warp-leader atomicAdd on an fp32 accumulator);
// the fp32 result is converted to fp16 at the end by a 1-thread kernel.
__global__ void dot_half2_kernel(const __half2* A, const __half2* B, float* acc32, int N2) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N2; i += stride) {
        float2 a = __half22float2(A[i]);
        float2 b = __half22float2(B[i]);
        acc += a.x * b.x + a.y * b.y;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(acc32, acc);
}

__global__ void dot_half_tail_kernel(const half* A, const half* B, float* acc32, int start,
                                     int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i < N) atomicAdd(acc32, __half2float(A[i]) * __half2float(B[i]));
}

__global__ void finalize_half_kernel(const float* acc32, half* result) {
    *result = __float2half(*acc32);
}

// A, B, result are device pointers (fp16). Platform zeroes result.
extern "C" void solve(const half* A, const half* B, half* result, int N) {
    // fp32 accumulator cached across calls (round-1/2 workspace-caching
    // pattern; measured ~flat at N=100M — the 200 MB 2-stream read is the
    // wall — but removes the per-call malloc + sync H2D memcpy, which the
    // small-shape rounds measured as a 9.5-16x pathology)
    static float* acc32 = nullptr;
    if (!acc32) cudaMalloc(&acc32, 4);
    cudaMemsetAsync(acc32, 0, 4);

    int N2 = N / 2;
    int threads = 256;
    int blocks = (N2 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (N2 > 0) dot_half2_kernel<<<blocks, threads>>>((const __half2*)A, (const __half2*)B, acc32, N2);
    if (N % 2) {
        dot_half_tail_kernel<<<1, threads>>>(A, B, acc32, N2 * 2, N);
    }
    finalize_half_kernel<<<1, 1>>>(acc32, result);
    cudaDeviceSynchronize();
}
