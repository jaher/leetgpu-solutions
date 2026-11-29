// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Reverse the array in place.
// Scalar path: thread i swaps input[i] <-> input[N-1-i] for i < N/2.
// Vectorized path (N % 4 == 0): view the array as n4 float4 blocks; block t
// from the start swaps with block n4-1-t from the end with all four
// components reversed (so element order within the pair flips too). Each
// thread does one 128-bit load + one 128-bit store per half-block.
__global__ void reverse_f4_kernel(float4* __restrict__ v, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = n4 - 1 - i;
    if (i < j) {
        float4 a = v[i];
        float4 b = v[j];
        // reverse components of each block
        float4 ar = make_float4(a.w, a.z, a.y, a.x);
        float4 br = make_float4(b.w, b.z, b.y, b.x);
        v[i] = br;
        v[j] = ar;
    } else if (i == j) {
        // middle block (odd n4): reverse components in place
        float4 a = v[i];
        v[i] = make_float4(a.w, a.z, a.y, a.x);
    }
}

__global__ void reverse_array(float* __restrict__ input, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = N - 1 - i;
    if (i < j) {
        float t = input[i];
        input[i] = input[j];
        input[j] = t;
    }
}

// input is device pointer
extern "C" void solve(float* input, int N) {
    if (N % 4 == 0) {
        int n4 = N / 4;
        reverse_f4_kernel<<<(n4 + 255) / 256, 256>>>((float4*)input, n4);
    } else {
        reverse_array<<<(N + 255) / 256, 256>>>(input, N);
    }
    cudaDeviceSynchronize();
}
