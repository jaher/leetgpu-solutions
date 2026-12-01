// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

__device__ unsigned int fnv1a_hash(unsigned int input) {
    const unsigned int FNV_PRIME = 16777619;
    const unsigned int OFFSET_BASIS = 2166136261;

    unsigned int hash = OFFSET_BASIS;

    for (int byte_pos = 0; byte_pos < 4; byte_pos++) {
        unsigned char byte = (input >> (byte_pos * 8)) & 0xFFu;
        hash = (hash ^ byte) * FNV_PRIME;
    }

    return hash;
}

// Apply FNV-1a hash R times to each element (wrapping 32-bit arithmetic).
// Bulk + tail (T59): the uint4 path (4 independent hash chains per thread,
// 4x ILP on the dependent-multiply chain) ALWAYS runs over the first
// N/4*4 elements when both buffers are 16B-aligned; a tiny tail kernel
// handles the remaining <4 elements — the all-or-nothing `if (N % 4 == 0)`
// gate is gone (a few leftover elements never downgrade the whole array
// to scalar).
__global__ void fnv1a_f4_kernel(const uint4* __restrict__ in4, uint4* __restrict__ out4,
                                int n4, int R) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        uint4 v = in4[i];
        unsigned int h0 = v.x, h1 = v.y, h2 = v.z, h3 = v.w;
        for (int r = 0; r < R; r++) {
            h0 = fnv1a_hash(h0);
            h1 = fnv1a_hash(h1);
            h2 = fnv1a_hash(h2);
            h3 = fnv1a_hash(h3);
        }
        out4[i] = make_uint4(h0, h1, h2, h3);
    }
}

// scalar tail: at most 3 elements
__global__ void fnv1a_tail_kernel(const int* __restrict__ input, unsigned int* __restrict__ output,
                                  int n4, int N, int R) {
    int i = n4 * 4 + threadIdx.x;
    if (i < N) {
        unsigned int h = (unsigned int)input[i];
        for (int r = 0; r < R; r++) h = fnv1a_hash(h);
        output[i] = h;
    }
}

__global__ void fnv1a_hash_kernel(const int* __restrict__ input, unsigned int* __restrict__ output,
                                  int N, int R) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        unsigned int h = (unsigned int)input[i];
        for (int r = 0; r < R; r++) h = fnv1a_hash(h);
        output[i] = h;
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, unsigned int* output, int N, int R) {
    bool aligned = ((((uintptr_t)input) % 16) == 0) && ((((uintptr_t)output) % 16) == 0);
    if (aligned) {
        int n4 = N / 4;
        fnv1a_f4_kernel<<<(n4 + 255) / 256, 256>>>((const uint4*)input, (uint4*)output, n4, R);
        int rem = N - n4 * 4;
        if (rem > 0)
            fnv1a_tail_kernel<<<1, 4>>>(input, output, n4, N, R);
    } else {
        fnv1a_hash_kernel<<<(N + 255) / 256, 256>>>(input, output, N, R);
    }
    cudaDeviceSynchronize();
}
