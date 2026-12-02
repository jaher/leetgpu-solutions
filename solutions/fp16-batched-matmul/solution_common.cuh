// Arch-neutral implementation for fp16-batched-matmul (LeetGPU #57, medium):
// the scalar one-thread-per-output fallback kernel and the host dispatch
// live here — plain fp32-accumulate CUDA-core code, identical across
// sm_90/sm_100/sm_121 (no tensor-core or async-path techniques). The
// arch-specific fast paths (WMMA 16x16x16 fragments + the cp.async
// double-buffered pipeline) live in solution_sm90.cu / solution_sm100.cu /
// solution_sm121.cu, which each define bmm_arch_launch() and then include
// this header.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void bmm_scalar_kernel(const half* A, const half* B, half* C, int BATCH, int M, int N,
                                  int K) {
    // one thread per output element, grid-stride over batch rows
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)BATCH * M * N;
    for (; idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int b = idx / ((long long)M * N);
        int rem = idx % ((long long)M * N);
        int r = rem / N;
        int c = rem % N;
        const half* a = A + ((size_t)b * M + r) * K;
        const half* bcol = B + (size_t)b * K * N + c;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += __half2float(a[k]) * __half2float(bcol[(size_t)k * N]);
        C[idx] = __float2half(acc);
    }
}

// arch-provided: per-arch fast paths (pipeline + plain WMMA dispatch)
void bmm_arch_launch(const half* A, const half* B, half* C, int BATCH, int M, int N, int K);

// A, B, C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int BATCH, int M, int N, int K) {
    if ((M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0)) {
        // fast path: arch file picks the pipeline (64x64 tiles, K%32==0) or
        // plain WMMA (32x32 tiles)
        bmm_arch_launch(A, B, C, BATCH, M, N, K);
    } else {
        // fallback: any M/N/K < 16 or non-multiples — fragment overhead
        // dominates; the upstream functional tests include these tiny shapes
        long long total = (long long)BATCH * M * N;
        int threads = 256;
        long long blocks = (total + threads - 1) / threads;
        if (blocks > 65535 * 16) blocks = 65535 * 16;
        bmm_scalar_kernel<<<(int)blocks, threads>>>(A, B, C, BATCH, M, N, K);
    }
    cudaDeviceSynchronize();
}