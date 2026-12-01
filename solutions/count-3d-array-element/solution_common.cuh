// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Count occurrences of value P in an N x M x K int32 array (flat buffer).
// Design: grid-stride compare + register count, warp-shuffle reduce (T37),
// warp-leader atomicAdd into the zeroed output.
// Bulk + tail (T59): the int4 path (4 compares per load) ALWAYS runs over
// the first total/4*4 elements when the base is 16B-aligned, and the same
// kernel scalar-compares the remaining <4 elements (same launch, order-
// independent count). The all-or-nothing `total % 4 == 0` gate is gone (a
// few leftover elements never downgrade the whole array to scalar).
__global__ void count_f4_kernel(const int4* __restrict__ input, int* __restrict__ output,
                                int n4, int total, int K) {
    int count = 0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n4; i += stride) {
        int4 v = input[i];
        count += (v.x == K) + (v.y == K) + (v.z == K) + (v.w == K);
    }
    // scalar tail: at most 3 elements (same launch)
    const int* s = (const int*)input;
    for (int j = n4 * 4 + blockIdx.x * blockDim.x + threadIdx.x; j < total; j += stride)
        count += (s[j] == K) ? 1 : 0;
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(output, count);
}

__global__ void count_kernel(const int* __restrict__ input, int* __restrict__ output,
                             int total, int P) {
    int count = 0;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < total; i += stride) count += (input[i] == P) ? 1 : 0;
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(output, count);
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int M, int K, int P) {
    int total = N * M * K;
    bool aligned = (((uintptr_t)input) % 16) == 0;
    if (aligned) {
        int n4 = total / 4;
        count_f4_kernel<<<1024, 256>>>((const int4*)input, output, n4, total, P);
    } else {
        count_kernel<<<1024, 256>>>(input, output, total, P);
    }
    cudaDeviceSynchronize();
}
