// Dot product (LeetGPU #17) variant benchmark — GB10 sm_121, N=4194304 fp32.
//   v0 two-level shared-mem tree + block atomics (classic PMPP)
//   v1 warp-shuffle grid-stride + warp-leader atomicAdd (solution)
//   v2 v1 with float4 vectorized loads (4 elems/thread/iter)
//   v3 v1 with __ldg read-only hints
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

__global__ void dot_shared(const float* A, const float* B, float* result, int N) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float acc = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) acc += A[i] * B[i];
    sdata[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(result, sdata[0]);
}

__global__ void dot_shuffle(const float* A, const float* B, float* result, int N) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N; i += stride) acc += A[i] * B[i];
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(result, acc);
}

__global__ void dot_float4(const float4* A, const float4* B, float* result, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 a = A[i], b = B[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(result, acc);
}

__global__ void dot_ldg(const float* __restrict__ A, const float* __restrict__ B, float* result,
                        int N) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N; i += stride) acc += __ldg(A + i) * __ldg(B + i);
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(result, acc);
}

static void fill_rand(float* d, size_t n, unsigned seed) {
    float* h = (float*)malloc(n * 4);
    srand(seed);
    for (size_t i = 0; i < n; i++) h[i] = (rand() % 2000 - 1000) / 1000.0f;
    CHECK(cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice));
    free(h);
}

int main() {
    int N = 4194304;
    float *A, *B, *R;
    CHECK(cudaMalloc(&A, (size_t)N * 4));
    CHECK(cudaMalloc(&B, (size_t)N * 4));
    CHECK(cudaMalloc(&R, 4));
    fill_rand(A, N, 1);
    fill_rand(B, N, 2);

    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    double gb = 2.0 * N * 4 / 1e9;
    auto bench = [&](const char* name, auto launch, int iters) {
        float zero = 0; CHECK(cudaMemcpy(R, &zero, 4, cudaMemcpyHostToDevice));
        launch(); CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(t0));
        for (int i = 0; i < iters; i++) {
            CHECK(cudaMemsetAsync(R, 0, 4));
            launch();
        }
        CHECK(cudaEventRecord(t1));
        CHECK(cudaEventSynchronize(t1));
        float ms; CHECK(cudaEventElapsedTime(&ms, t0, t1)); ms /= iters;
        printf("%-44s %8.4f ms  %7.1f GB/s\n", name, ms, gb / ms * 1000.0);
    };
    printf("Dot-product variants on GB10: N=%d fp32\n", N);
    bench("v0 shared-mem tree + block atomics", [&]() {
        dot_shared<<<1024, 256>>>(A, B, R, N);
    }, 50);
    bench("v1 warp-shuffle grid-stride (solution)", [&]() {
        dot_shuffle<<<1024, 256>>>(A, B, R, N);
    }, 50);
    bench("v2 float4 vectorized", [&]() {
        dot_float4<<<1024, 256>>>((const float4*)A, (const float4*)B, R, N / 4);
    }, 50);
    bench("v3 __ldg read-only", [&]() {
        dot_ldg<<<1024, 256>>>(A, B, R, N);
    }, 50);
    return 0;
}
