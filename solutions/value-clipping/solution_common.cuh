// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Clamp values to [lo, hi]: output[i] = min(max(input[i], lo), hi).
// Single-launch bulk+tail (T59 revised): the float4 path covers the first
// N/4*4 elements and block 0's first 4 threads fold in the <=3 leftovers.
// The separate 1x4 tail kernel cost ~28% of wall at N % 4 != 0 and nothing at
// N % 4 == 0, so it is removed rather than hidden behind a CUDA graph — a
// captured single-kernel replay measured 0.00177 ms vs 0.00166 ms raw, i.e.
// graph replay is SLOWER than a raw launch on this part.
__global__ void clip_f4_kernel(const float* __restrict__ input, float* __restrict__ output,
                               float lo, float hi, int n4, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = ((const float4*)input)[i];
        float x = v.x < lo ? lo : v.x; float y = v.y < lo ? lo : v.y;
        float z = v.z < lo ? lo : v.z; float w = v.w < lo ? lo : v.w;
        ((float4*)output)[i] =
            make_float4(x > hi ? hi : x, y > hi ? hi : y, z > hi ? hi : z, w > hi ? hi : w);
    }
    // <=3 leftover elements, handled by block 0's first 4 threads.
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        int j = n4 * 4 + threadIdx.x;
        if (j < N) {
            float v = input[j] < lo ? lo : input[j];
            output[j] = v > hi ? hi : v;
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, float lo, float hi, int N) {
    int n4 = N / 4;
    // max(1, ...): when n4 == 0 (N < 4) the bulk path is empty but the tail
    // still has to run, so the grid must never be zero-sized.
    int blocks = (n4 + 255) / 256;
    if (blocks == 0) blocks = 1;
    clip_f4_kernel<<<blocks, 256>>>(input, output, lo, hi, n4, N);
    cudaDeviceSynchronize();
}
