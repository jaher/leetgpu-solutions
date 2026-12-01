// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// output = [A[0], B[0], A[1], B[1], ...]
// Bulk + tail (T59): the float4 path (4 elements from A and 4 from B per
// thread, two consecutive float4 stores) ALWAYS runs over the first
// N/4*4 elements; when N % 4 != 0 a tiny tail kernel handles the remaining
// <4 elements — the all-or-nothing `if (N % 4 == 0)` gate is gone (a few
// leftover elements never downgrade the whole array to scalar).
__global__ void interleave_f4_kernel(const float4* __restrict__ A, const float4* __restrict__ B,
                                     float4* __restrict__ out4, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = A[i];
        float4 b = B[i];
        // interleave: out[2*4*i + 2*k] = a_k, out[2*4*i + 2*k + 1] = b_k
        float4 lo = make_float4(a.x, b.x, a.y, b.y);
        float4 hi = make_float4(a.z, b.z, a.w, b.w);
        out4[2 * i] = lo;
        out4[2 * i + 1] = hi;
    }
}

// scalar tail: at most 3 elements (output at 2*(n4*4) onward, still 8B-aligned)
__global__ void interleave_tail_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                       float* __restrict__ output, int n4, int N) {
    int i = n4 * 4 + threadIdx.x;
    if (i < N) {
        output[2 * i] = A[i];
        output[2 * i + 1] = B[i];
    }
}

// A, B, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* output, int N) {
    int n4 = N / 4;
    interleave_f4_kernel<<<(n4 + 255) / 256, 256>>>((const float4*)A, (const float4*)B,
                                                    (float4*)output, n4);
    int rem = N - n4 * 4;
    if (rem > 0)
        interleave_tail_kernel<<<1, 4>>>(A, B, output, n4, N);
    cudaDeviceSynchronize();
}
