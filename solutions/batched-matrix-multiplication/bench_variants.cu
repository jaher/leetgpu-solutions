// Round-3 variants for batched-matmul (measurement harness, not shipped).
//   v0: shipped 32x32 tile, RB=4 (8x8 threads = 64)
//   v1: 64x64 tile, RB=4 (16x16 threads = 256), float4 staging + TILE+4 pad
//   v2: shipped shape with 2 batches per block (grid.x halved)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#define TILE 32
#define RB 4

__global__ void v0_kernel(const float* A, const float* B, float* C, int BATCH, int M, int N,
                          int K) {
    __shared__ float As[TILE][TILE + 4];
    __shared__ float Bs[TILE][TILE + 4];
    int block_m = blockIdx.y * TILE;
    int block_n = blockIdx.z * TILE;
    int batch = blockIdx.x;
    if (batch >= BATCH) return;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[RB][RB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;
    const float* Ab = A + (size_t)batch * M * K;
    const float* Bb = B + (size_t)batch * K * N;
    float* Cb = C + (size_t)batch * M * N;
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    for (int t = 0; t < num_tiles; t++) {
        if (vec_ok) {
            const int t4 = TILE / 4;
            const int nslots = TILE * t4;
            const float4* a4 = (const float4*)Ab;
            const float4* b4 = (const float4*)Bb;
            for (int idx = tx + ty * (TILE / RB); idx < nslots; idx += (TILE / RB) * (TILE / RB)) {
                int r = idx / t4, f4 = idx % t4;
                int grow_a = block_m + r, gcol_a = t * TILE + f4 * 4;
                bool in_a = (grow_a < M) && (gcol_a + 4 <= K);
                float4 za = in_a ? a4[(size_t)grow_a * (K / 4) + (gcol_a / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&As[r][f4 * 4] = za;
                int grow_b = t * TILE + r, gcol_b = block_n + f4 * 4;
                bool in_b = (grow_b < K) && (gcol_b + 4 <= N);
                float4 zb = in_b ? b4[(size_t)grow_b * (N / 4) + (gcol_b / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&Bs[r][f4 * 4] = zb;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++) {
            float a_reg[RB], b_reg[RB];
            for (int i = 0; i < RB; i++) a_reg[i] = As[ty * RB + i][kk];
            for (int j = 0; j < RB; j++) b_reg[j] = Bs[kk][tx * RB + j];
            for (int i = 0; i < RB; i++)
                for (int j = 0; j < RB; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) {
            int r = block_m + ty * RB + i, c = block_n + tx * RB + j;
            if (r < M && c < N) Cb[(size_t)r * N + c] = acc[i][j];
        }
}

// v1: 64x64 tile, 256 threads, float4 staging
__global__ void __launch_bounds__(256)
v1_kernel(const float* A, const float* B, float* C, int BATCH, int M, int N, int K) {
    __shared__ float As[64][64 + 4];
    __shared__ float Bs[64][64 + 4];
    int block_m = blockIdx.y * 64;
    int block_n = blockIdx.z * 64;
    int batch = blockIdx.x;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    int num_tiles = (K + 64 - 1) / 64;
    const float* Ab = A + (size_t)batch * M * K;
    const float* Bb = B + (size_t)batch * K * N;
    float* Cb = C + (size_t)batch * M * N;
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    for (int t = 0; t < num_tiles; t++) {
        if (vec_ok) {
            const int t4 = 16;
            const float4* a4 = (const float4*)Ab;
            const float4* b4 = (const float4*)Bb;
            for (int idx = tx + ty * 16; idx < 64 * t4; idx += 256) {
                int r = idx / t4, f4 = idx % t4;
                int grow_a = block_m + r, gcol_a = t * 64 + f4 * 4;
                bool in_a = (grow_a < M) && (gcol_a + 4 <= K);
                float4 za = in_a ? a4[(size_t)grow_a * (K / 4) + (gcol_a / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&As[r][f4 * 4] = za;
                int grow_b = t * 64 + r, gcol_b = block_n + f4 * 4;
                bool in_b = (grow_b < K) && (gcol_b + 4 <= N);
                float4 zb = in_b ? b4[(size_t)grow_b * (N / 4) + (gcol_b / 4)]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)&Bs[r][f4 * 4] = zb;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < 64; kk++) {
            float a_reg[4], b_reg[4];
            for (int i = 0; i < 4; i++) a_reg[i] = As[ty * 4 + i][kk];
            for (int j = 0; j < 4; j++) b_reg[j] = Bs[kk][tx * 4 + j];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            int r = block_m + ty * 4 + i, c = block_n + tx * 4 + j;
            if (r < M && c < N) Cb[(size_t)r * N + c] = acc[i][j];
        }
}

int main() {
    int BATCH = 32, M = 256, N = 256, K = 256;
    std::mt19937 rng(2);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> A((size_t)BATCH*M*K), B((size_t)BATCH*K*N), C((size_t)BATCH*M*N);
    for (auto& v : A) v = nd(rng);
    for (auto& v : B) v = nd(rng);
    float *da, *db, *dc;
    cudaMalloc(&da, A.size()*4); cudaMalloc(&db, B.size()*4); cudaMalloc(&dc, C.size()*4);
    cudaMemcpy(da, A.data(), A.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, B.data(), B.size()*4, cudaMemcpyHostToDevice);
    double gf = 2.0 * BATCH * M * N * K / 1e9;
    // gate + time v0
    auto time = [&](const char* name, auto&& fn) {
        fn();
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-28s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        // correctness vs v0 output? use host ref for batch 0
        std::vector<float> c0((size_t)M * N);
        cudaMemcpy(c0.data(), dc, c0.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0; bool ok = true;
        for (int r = 0; r < M; r++)
            for (int c = 0; c < N; c++) {
                double acc = 0;
                for (int k = 0; k < K; k++) acc += (double)A[r * K + k] * B[k * N + c];
                double d = fabs(c0[(size_t)r * N + c] - acc) / (1e-3 + 1e-3 * fabs(acc));
                if (d > worst) worst = d;
                if (d > 1) ok = false;
            }
        if (!ok) { printf("  %-28s WRONG (worst %.2f)\n", name, worst); return; }
        float best = 1e9f;
        for (int run = 0; run < 3; run++)
            for (int r2 = 0; r2 < 5; r2++) {
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn();
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-28s %8.4f ms  (%7.1f GFLOPS)\n", name, best, gf / (best / 1e3));
    };
    time("v0 shipped 32x32 (64 thr)", [&] {
        v0_kernel<<<dim3(BATCH, M / 32, N / 32), dim3(8, 8)>>>(da, db, dc, BATCH, M, N, K);
    });
    time("v1 64x64 tile (256 thr)", [&] {
        v1_kernel<<<dim3(BATCH, M / 64, N / 64), dim3(16, 16)>>>(da, db, dc, BATCH, M, N, K);
    });
    cudaFree(da); cudaFree(db); cudaFree(dc);
    return 0;
}
