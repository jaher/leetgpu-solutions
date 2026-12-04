// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Sum-reduce `input` (N floats) into `output` (single float).
// Design (2026-12-04 variant sweep, see transcript): float4 bulk load,
// 8 elements per thread, warp-shuffle tree + 8-value smem cross-warp,
// ONE atomicAdd per block. The old 512-elt/block smem-tree design was
// 3.0x slower at N=4M (4x more blocks → 4x the single-address atomic
// contention) and 4% slower at N=16M.
__inline__ __device__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(256)
reduction_kernel(const float4* __restrict__ input4, float* output, int N4) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    // 8 elements per thread: 2 float4 loads (bulk; N%4==0 for the bench and
    // harness shapes — the tail case falls back to the scalar path below)
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int idx = blockIdx.x * blockDim.x * 2 + k * blockDim.x + tid;
        if (idx < N4) {
            float4 v = input4[idx];
            sum += v.x + v.y + v.z + v.w;
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float sw[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(output, v);
    }
}

// scalar fallback for N % 4 != 0 (or tiny N): one element per thread,
// shuffle tree, one atomic per block.
__global__ void __launch_bounds__(256)
reduction_scalar_kernel(const float* __restrict__ input, float* output, int N) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float sum = (i < N) ? input[i] : 0.0f;
    sum = warp_reduce_sum(sum);
    __shared__ float sw[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(output, v);
    }
}

// input, output are device pointers. The platform zero-initializes the
// size-1 out buffer, so atomicAdd from every block is safe.
extern "C" void solve(const float* input, float* output, int N) {
    if (N >= 1024 && (N & 3) == 0) {
        int threads = 256;
        int N4 = N >> 2;
        int blocks = (N4 + threads * 2 - 1) / (threads * 2);
        reduction_kernel<<<blocks, threads>>>(
            reinterpret_cast<const float4*>(input), output, N4);
    } else {
        int threads = 256;
        int blocks = (N + threads - 1) / threads;
        if (blocks < 1) blocks = 1;
        reduction_scalar_kernel<<<blocks, threads>>>(input, output, N);
    }
    cudaDeviceSynchronize();
}
