// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// SwiGLU: output[i] = silu(input[i]) * input[i + halfN], silu(x) = x * sigmoid(x).
// input has N elements (N even), output N/2.
// Vectorized: float4 when halfN % 4 == 0 (both halves 16B aligned); scalar fallback otherwise.
__global__ void swiglu_f4_kernel(const float4* __restrict__ input, float4* __restrict__ output,
                                 int half4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < half4) {
        float4 a = input[i];               // silu half
        float4 b = input[i + half4];       // multiply half
        output[i] = make_float4(
            a.x / (1.0f + expf(-a.x)) * b.x,
            a.y / (1.0f + expf(-a.y)) * b.y,
            a.z / (1.0f + expf(-a.z)) * b.z,
            a.w / (1.0f + expf(-a.w)) * b.w);
    }
}

__global__ void swiglu_kernel(const float* __restrict__ input, float* __restrict__ output,
                              int halfN) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < halfN) {
        float x1 = input[i];
        float x2 = input[i + halfN];
        output[i] = x1 / (1.0f + expf(-x1)) * x2;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    if (halfN % 4 == 0) {
        int half4 = halfN / 4;
        swiglu_f4_kernel<<<(half4 + 255) / 256, 256>>>((const float4*)input, (float4*)output, half4);
    } else {
        swiglu_kernel<<<(halfN + 255) / 256, 256>>>(input, output, halfN);
    }
    cudaDeviceSynchronize();
}
