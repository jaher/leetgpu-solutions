// Arch-independent implementation: zero + atomic scatter has no arch-specific
// path; compiled for all three targets.
#include <cuda_runtime.h>

// Scatter Add (LeetGPU #125, medium): output[index[n]] += src[n, :] for all n
// (torch index_add_ along dim 0). The output buffer arrives UNINITIALIZED —
// the reference zeroes it first, so the solve must zero it too before the
// atomic accumulation.
//
// Design: two kernels.
//   1. zero pass (M*D floats, grid-stride);
//   2. scatter pass: one thread per (n, d) — coalesced reads of src, atomicAdd
//      on output[index[n]*D + d]. fp32 atomics are exact per-op; ordering
//      differences vs the CPU reference are within the 1e-4 tolerance.
// Perf shape N=1M, D=128, M=50k: 128M atomicAdds is the roofline; the reads
// of src are fully coalesced, the scattered writes hit L2 (output is 25.6 MB,
// larger than perfect for L2 but heavily reused by the hot-index distribution).
__global__ void zero_kernel(float* __restrict__ out, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) out[i] = 0.0f;
}

__global__ void scatter_kernel(const float* __restrict__ src, const int* __restrict__ index,
                               float* __restrict__ out, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    long long total = (long long)N * D;
    for (; i < total; i += stride) {
        int n = (int)(i / D);
        int d = (int)(i % D);
        atomicAdd(&out[(size_t)index[n] * D + d], src[i]);
    }
}

// src, index, output are device pointers
extern "C" void solve(const float* src, const int* index, float* output, int N, int D, int M) {
    long long total = (long long)M * D;
    int zb = (int)((total + 255) / 256);
    if (zb > 2048) zb = 2048;
    zero_kernel<<<zb, 256>>>(output, total);
    long long ntot = (long long)N * D;
    int sb = (int)((ntot + 255) / 256);
    if (sb > 8192) sb = 8192;
    scatter_kernel<<<sb, 256>>>(src, index, output, N, D);
    cudaDeviceSynchronize();
}
