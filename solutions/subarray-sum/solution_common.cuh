// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Sum input[S..E] (inclusive) — grid-stride + warp-shuffle reduce + warp-leader
// atomicAdd into the zeroed output.
// Vectorized: int4 loads when the range length is a multiple of 4 and the start
// is 16B-aligned (lane-strided int4 reads); scalar fallback otherwise.
__global__ void subarray_f4_kernel(const int4* __restrict__ input, int* __restrict__ output,
                                   int n4, int base4) {
    int count = 0;
    int idx = base4 + blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < base4 + n4; i += stride) {
        int4 v = input[i];
        count += v.x + v.y + v.z + v.w;
    }
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(output, count);
}

__global__ void subarray_sum_kernel(const int* __restrict__ input, int* __restrict__ output,
                                    int S, int E) {
    int count = 0;
    int idx = S + blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i <= E; i += stride) count += input[i];
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(output, count);
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int S, int E) {
    long long len = (long long)E - S + 1;
    bool aligned = ((((uintptr_t)input) + (size_t)S * 4) % 16) == 0;
    if (len >= 4 && len % 4 == 0 && aligned) {
        int n4 = (int)(len / 4);
        int base4 = S / 4;
        subarray_f4_kernel<<<1024, 256>>>((const int4*)input, output, n4, base4);
    } else {
        subarray_sum_kernel<<<1024, 256>>>(input, output, S, E);
    }
    cudaDeviceSynchronize();
}
