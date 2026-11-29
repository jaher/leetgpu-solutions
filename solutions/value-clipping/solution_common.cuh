// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Clamp values to [lo, hi]: output[i] = min(max(input[i], lo), hi).
// Vectorized: float4 loads/stores when N % 4 == 0; scalar fallback otherwise.
__global__ void clip_f4_kernel(const float4* __restrict__ input, float4* __restrict__ output,
                               float lo, float hi, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = input[i];
        float x = v.x < lo ? lo : v.x; float y = v.y < lo ? lo : v.y;
        float z = v.z < lo ? lo : v.z; float w = v.w < lo ? lo : v.w;
        output[i] = make_float4(x > hi ? hi : x, y > hi ? hi : y, z > hi ? hi : z, w > hi ? hi : w);
    }
}

__global__ void clip_kernel(const float* __restrict__ input, float* __restrict__ output,
                            float lo, float hi, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = input[i] < lo ? lo : input[i];
        output[i] = v > hi ? hi : v;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, float lo, float hi, int N) {
    if (N % 4 == 0) {
        int n4 = N / 4;
        clip_f4_kernel<<<(n4 + 255) / 256, 256>>>((const float4*)input, (float4*)output, lo, hi, n4);
    } else {
        clip_kernel<<<(N + 255) / 256, 256>>>(input, output, lo, hi, N);
    }
    cudaDeviceSynchronize();
}
