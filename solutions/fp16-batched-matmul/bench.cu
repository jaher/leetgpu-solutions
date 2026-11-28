// FP16 Batched matmul (LeetGPU #57) variant benchmark — GB10 sm_121.
// Perf shape BATCH=32, M=N=K=256, fp16 in/out fp32 acc.
//   v0 scalar fp32-acc      — one thread per output
//   v1 WMMA 16x16x16        — 2x2 warp grid per 32x32 block tile (solution)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>

using namespace nvcuda;
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

__global__ void bmm_scalar(const half* A, const half* B, half* C, int BATCH, int M, int N,
                           int K) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)BATCH * M * N;
    for (; idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int b = idx / ((long long)M * N);
        int rem = idx % ((long long)M * N);
        int r = rem / N, c = rem % N;
        const half* a = A + ((size_t)b * M + r) * K;
        const half* bcol = B + (size_t)b * K * N + c;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += __half2float(a[k]) * __half2float(bcol[(size_t)k * N]);
        C[idx] = __float2half(acc);
    }
}

#define WARP_M 2
#define WARP_N 2
__global__ void bmm_wmma(const half* A, const half* B, half* C, int BATCH, int M, int N, int K) {
    int batch = blockIdx.x;
    int tile_m0 = blockIdx.y * (16 * WARP_M);
    int tile_n0 = blockIdx.z * (16 * WARP_N);
    int warp = threadIdx.x / 32;
    int warp_m = warp / WARP_N, warp_n = warp % WARP_N;
    int tile_m = tile_m0 + warp_m * 16, tile_n = tile_n0 + warp_n * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    const half* Ab = A + (size_t)batch * M * K;
    const half* Bb = B + (size_t)batch * K * N;
    for (int k0 = 0; k0 < K; k0 += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, Ab + (size_t)tile_m * K + k0, K);
        wmma::load_matrix_sync(b_frag, Bb + (size_t)k0 * N + tile_n, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    __shared__ float smem_c[WARP_M * 16][WARP_N * 16];
    wmma::store_matrix_sync(&smem_c[warp_m * 16][warp_n * 16], c_frag, WARP_N * 16,
                            wmma::mem_row_major);
    __syncthreads();
    int tid_in_warp = threadIdx.x % 32;
    for (int idx = tid_in_warp; idx < 16 * 16 * WARP_M * WARP_N; idx += 32) {
        int r = idx / (16 * WARP_N), c = idx % (16 * WARP_N);
        C[(size_t)batch * M * N + (size_t)(tile_m0 + r) * N + tile_n0 + c] =
            __float2half(smem_c[r][c]);
    }
}

static void fill_rand_half(half* d, size_t n, unsigned seed) {
    half* h = (half*)malloc(n * sizeof(half));
    srand(seed);
    for (size_t i = 0; i < n; i++) h[i] = __float2half((rand() % 1000 - 500) / 100.0f);
    CHECK(cudaMemcpy(d, h, n * sizeof(half), cudaMemcpyHostToDevice));
    free(h);
}

int main() {
    int BATCH = 32, M = 256, N = 256, K = 256;
    size_t na = (size_t)BATCH * M * K, nb = (size_t)BATCH * K * N, nc = (size_t)BATCH * M * N;
    half *A, *B, *C;
    CHECK(cudaMalloc(&A, na * 2)); CHECK(cudaMalloc(&B, nb * 2)); CHECK(cudaMalloc(&C, nc * 2));
    fill_rand_half(A, na, 1); fill_rand_half(B, nb, 2);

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
        printf("%-30s %8.4f ms  %8.1f GFLOPS\n", name, ms, gflop / ms * 1000.0);
    };
    printf("FP16 batched matmul variants on GB10: BATCH=%d M=N=K=%d\n", BATCH, M);
    bench("v0 scalar fp32-acc", [&]() { bmm_scalar<<<1280, 256>>>(A, B, C, BATCH, M, N, K); }, 20);
    bench("v1 WMMA 2x2 warp tile", [&]() {
        dim3 grid(BATCH, M / 32, N / 32);
        bmm_wmma<<<grid, 128>>>(A, B, C, BATCH, M, N, K);
    }, 20);
    return 0;
}
