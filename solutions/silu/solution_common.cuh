// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// SiLU (LeetGPU #52): output = x * sigmoid(x) = x / (1 + exp(-x)).
// Single-launch bulk+tail (T59 revised): the float4 path covers the first
// N/4*4 elements and block 0's first 4 threads fold in the <=3 leftovers.
// The previous form launched a separate 1x4 tail kernel whenever N % 4 != 0;
// at this problem's size that second launch is ~28% of wall (0.00758 ->
// 0.00545 ms at N=49999) and costs nothing at N % 4 == 0 (0.00525 vs 0.00547
// ms, inside noise), so it is removed rather than hidden behind a CUDA graph.
// A graph cannot help here: a captured single-kernel replay measured 0.00176
// ms against 0.00167 ms for the raw launch — replay is SLOWER than a launch.
__global__ void silu_f4_kernel(const float* __restrict__ input, float* __restrict__ output,
                               int n4, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = ((const float4*)input)[i];
        ((float4*)output)[i] =
            make_float4(v.x / (1.0f + expf(-v.x)), v.y / (1.0f + expf(-v.y)),
                        v.z / (1.0f + expf(-v.z)), v.w / (1.0f + expf(-v.w)));
    }
    // <=3 leftover elements, handled by block 0's first 4 threads.
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        int j = n4 * 4 + threadIdx.x;
        if (j < N) output[j] = input[j] / (1.0f + expf(-input[j]));
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int n4 = N / 4;
    // max(1, ...): when n4 == 0 (N < 4) the bulk path is empty but the tail
    // still has to run, so the grid must never be zero-sized.
    int blocks = (n4 + 255) / 256;
    if (blocks == 0) blocks = 1;
    silu_f4_kernel<<<blocks, 256>>>(input, output, n4, N);
    cudaDeviceSynchronize();
}
