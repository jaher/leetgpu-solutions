#include <cuda_fp16.h>
#include <cuda_runtime.h>

// GEMM on fp16 tensors: C = alpha * A(M,K) B(K,N) + beta * C(M,N)
// Reference computes in fp32 then rounds back to fp16; we accumulate in float.
__global__ void gemm_kernel(const half* A, const half* B, half* C, int M, int N, int K,
                            float alpha, float beta) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    const half* a = A + (size_t)row * K;
    const half* b = B + col;  // column-major access over b[k*N + col]
    for (int k = 0; k < K; k++) acc += __half2float(a[k]) * __half2float(b[(size_t)k * N]);

    float c_old = __half2float(C[(size_t)row * N + col]);
    C[(size_t)row * N + col] = __float2half(alpha * acc + beta * c_old);
}

// A, B, and C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha,
                      float beta) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + 15) / 16, (M + 15) / 16);
    gemm_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
