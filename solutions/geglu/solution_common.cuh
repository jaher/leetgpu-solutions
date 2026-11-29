// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// GEGLU: output[i] = input[i] * gelu(input[i + halfN])
// gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
// Vectorized: float4 when halfN % 4 == 0 (both halves 16B aligned, reads stay
// within their own half); scalar fallback otherwise.
__global__ void geglu_f4_kernel(const float4* __restrict__ input, float4* __restrict__ output,
                                int half4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < half4) {
        float4 a = input[i];               // gate half
        float4 b = input[i + half4];       // gelu half
        output[i] = make_float4(
            a.x * (0.5f * b.x * (1.0f + erff(b.x * 0.70710678118654752440f))),
            a.y * (0.5f * b.y * (1.0f + erff(b.y * 0.70710678118654752440f))),
            a.z * (0.5f * b.z * (1.0f + erff(b.z * 0.70710678118654752440f))),
            a.w * (0.5f * b.w * (1.0f + erff(b.w * 0.70710678118654752440f))));
    }
}

__global__ void geglu_kernel(const float* __restrict__ input, float* __restrict__ output,
                             int halfN) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < halfN) {
        float x1 = input[i];
        float x2 = input[i + halfN];
        float gelu = 0.5f * x2 * (1.0f + erff(x2 * 0.70710678118654752440f));
        output[i] = x1 * gelu;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    if (halfN % 4 == 0) {
        int half4 = halfN / 4;
        geglu_f4_kernel<<<(half4 + 255) / 256, 256>>>((const float4*)input, (float4*)output, half4);
    } else {
        geglu_kernel<<<(halfN + 255) / 256, 256>>>(input, output, halfN);
    }
    cudaDeviceSynchronize();
}
