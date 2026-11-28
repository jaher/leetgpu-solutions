// CCE loss (LeetGPU #25) variant benchmark — GB10 sm_121. N=10000, C=1000.
//   v0 one-thread-per-row (C-loop serial per thread)
//   v1 one-warp-per-row warp-shuffle (solution)
//   v2 one-block-per-row shared-mem reduction
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <math.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

__global__ void cce_thread(const float* logits, const int* labels, float* loss, int N, int C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* lg = logits + (size_t)row * C;
    float mx = -INFINITY;
    for (int i = 0; i < C; i++) mx = fmaxf(mx, lg[i]);
    float s = 0.0f;
    for (int i = 0; i < C; i++) s += __expf(lg[i] - mx);
    float lse = mx + logf(s);
    atomicAdd(loss, lse - lg[labels[row]]);
}

__global__ void cce_warp(const float* logits, const int* labels, float* loss, int N, int C) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    const float* lg = logits + (size_t)row * C;
    float mx = -INFINITY;
    for (int i = lane; i < C; i += 32) mx = fmaxf(mx, lg[i]);
    for (int off = 16; off > 0; off >>= 1) {
        float v = __shfl_down_sync(0xffffffffu, mx, off);
        mx = fmaxf(mx, v);
    }
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float s = 0.0f;
    for (int i = lane; i < C; i += 32) s += __expf(lg[i] - mx);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    s = __shfl_sync(0xffffffffu, s, 0);
    if (lane == 0) atomicAdd(loss, mx + logf(s) - lg[labels[row]]);
}

__global__ void cce_block(const float* logits, const int* labels, float* loss, int N, int C) {
    __shared__ float smx, ss;
    __shared__ float red[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (tid == 0) { smx = -INFINITY; ss = 0.0f; }
    __syncthreads();
    const float* lg = logits + (size_t)row * C;
    float mx = -INFINITY;
    for (int i = tid; i < C; i += blockDim.x) mx = fmaxf(mx, lg[i]);
    red[tid] = mx;
    __syncthreads();
    if (tid == 0) {
        for (int i = 0; i < blockDim.x; i++) smx = fmaxf(smx, red[i]);
    }
    __syncthreads();
    float s = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) s += __expf(lg[i] - smx);
    red[tid] = s;
    __syncthreads();
    if (tid == 0) {
        for (int i = 0; i < blockDim.x; i++) ss += red[i];
        atomicAdd(loss, smx + logf(ss) - lg[labels[row]]);
    }
}

static void fill_rand(float* d, size_t n, unsigned seed) {
    float* h = (float*)malloc(n * 4);
    srand(seed);
    for (size_t i = 0; i < n; i++) h[i] = (rand() % 2000 - 1000) / 100.0f;
    CHECK(cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice));
    free(h);
}

int main() {
    int N = 10000, C = 1000;
    float* L; int* Y; float* R;
    size_t nl = (size_t)N * C;
    CHECK(cudaMalloc(&L, nl * 4));
    CHECK(cudaMalloc(&Y, N * 4));
    CHECK(cudaMalloc(&R, 4));
    fill_rand(L, nl, 1);
    {
        int* h = (int*)malloc(N * 4);
        srand(99);
        for (int i = 0; i < N; i++) h[i] = rand() % C;
        CHECK(cudaMemcpy(Y, h, N * 4, cudaMemcpyHostToDevice));
        free(h);
    }
    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    double gb = (double)nl * 4 / 1e9;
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
        printf("%-40s %8.4f ms  %7.1f GB/s\n", name, ms, gb / ms * 1000.0);
    };
    printf("CCE-loss variants on GB10: N=%d C=%d\n", N, C);
    bench("v0 one-thread-per-row", [&]() { cce_thread<<<(N + 255) / 256, 256>>>(L, Y, R, N, C); }, 20);
    bench("v1 one-warp-per-row (solution)", [&]() {
        cce_warp<<<(N + 7) / 8, 256>>>(L, Y, R, N, C);
    }, 20);
    bench("v2 one-block-per-row", [&]() { cce_block<<<N, 256>>>(L, Y, R, N, C); }, 20);
    return 0;
}
