// Batched matmul (LeetGPU #30) variant benchmark — GB10 sm_121.
// Perf shape BATCH=32, M=N=K=256, fp32.
//   v0 naive        — one thread per output, fp32 acc
//   v1 smem 16x16   — simple tiling, 1 elem/thread
//   v2 smem 32x32 regblock 4x4 — chosen solution
//   v3 WMMA tf32    — tensor cores via tf32 (precision caveat vs 1e-5 tol)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>

using namespace nvcuda;
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

__global__ void bmm_naive(const float* A, const float* B, float* C, int BATCH, int M, int N,
                          int K) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)BATCH * M * N;
    for (; idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int b = idx / ((long long)M * N);
        int rem = idx % ((long long)M * N);
        int r = rem / N, c = rem % N;
        const float* a = A + ((size_t)b * M + r) * K;
        const float* bcol = B + (size_t)b * K * N + c;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += a[k] * bcol[(size_t)k * N];
        C[idx] = acc;
    }
}

#define TILE 32
#define RB 4
__global__ void bmm_regblock(const float* A, const float* B, float* C, int BATCH, int M, int N,
                             int K) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int block_m = blockIdx.y * TILE, block_n = blockIdx.z * TILE, batch = blockIdx.x;
    if (batch >= BATCH) return;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[RB][RB];
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;
    const float* Ab = A + (size_t)batch * M * K;
    const float* Bb = B + (size_t)batch * K * N;
    float* Cb = C + (size_t)batch * M * N;
    for (int t = 0; t < num_tiles; t++) {
#pragma unroll
        for (int i = 0; i < RB; i++) {
            int row = block_m + ty * RB + i, col = t * TILE + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                As[ty * RB + i][tx * RB + j] =
                    (row < M && col + j < K) ? Ab[(size_t)row * K + col + j] : 0.0f;
            int r2 = t * TILE + ty * RB + i, c2 = block_n + tx * RB;
#pragma unroll
            for (int j = 0; j < RB; j++)
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 + j < N) ? Bb[(size_t)r2 * N + c2 + j] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TILE; kk++) {
            float a_reg[RB], b_reg[RB];
#pragma unroll
            for (int i = 0; i < RB; i++) a_reg[i] = As[ty * RB + i][kk];
#pragma unroll
            for (int j = 0; j < RB; j++) b_reg[j] = Bs[kk][tx * RB + j];
#pragma unroll
            for (int i = 0; i < RB; i++)
#pragma unroll
                for (int j = 0; j < RB; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
        for (int j = 0; j < RB; j++) {
            int r = block_m + ty * RB + i, c = block_n + tx * RB + j;
            if (r < M && c < N) Cb[(size_t)r * N + c] = acc[i][j];
        }
}

// WMMA on fp32 requires tf32 fragments (m16n16k8) — precision below the
// 1e-5 tolerance; not benchmarked further (see transcript note).

static void fill_rand(float* d, size_t n, unsigned seed) {
    float* h = (float*)malloc(n * sizeof(float));
    srand(seed);
    for (size_t i = 0; i < n; i++) h[i] = (rand() % 2000 - 1000) / 100.0f;
    CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    free(h);
}

int main() {
    int BATCH = 32, M = 256, N = 256, K = 256;
    size_t na = (size_t)BATCH * M * K, nb = (size_t)BATCH * K * N, nc = (size_t)BATCH * M * N;
    float *A, *B, *C;
    CHECK(cudaMalloc(&A, na * 4)); CHECK(cudaMalloc(&B, nb * 4)); CHECK(cudaMalloc(&C, nc * 4));
    fill_rand(A, na, 1); fill_rand(B, nb, 2);

    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    double gflop = 2.0 * BATCH * M * N * K / 1e9;

    auto bench = [&](const char* name, auto launch, int iters) {
        launch(); CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(t0));
        for (int i = 0; i < iters; i++) launch();
        CHECK(cudaEventRecord(t1));
        CHECK(cudaEventSynchronize(t1));
        float ms; CHECK(cudaEventElapsedTime(&ms, t0, t1)); ms /= iters;
        printf("%-34s %8.4f ms  %8.1f GFLOPS\n", name, ms, gflop / ms * 1000.0);
    };
    printf("Batched matmul variants on GB10: BATCH=%d M=N=K=%d fp32\n", BATCH, M);
    bench("v0 naive grid-stride", [&]() {
        bmm_naive<<<1280, 256>>>(A, B, C, BATCH, M, N, K);
    }, 20);
    bench("v2 smem 32x32 regblock 4x4", [&]() {
        dim3 grid(BATCH, (M + 31) / 32, (N + 31) / 32);
        dim3 block(8, 8);
        bmm_regblock<<<grid, block>>>(A, B, C, BATCH, M, N, K);
    }, 20);
    return 0;
}
