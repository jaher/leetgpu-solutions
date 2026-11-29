// Perf: Grouped GEMM — upstream perf shape G=8, M_total=8192, K=1024,
// N=2048 (34.4 GFLOP, unbalanced expert routing).
// Variants:
//   v1: register-blocked 64x64 tile, 4x4/thread, k-chunked (shipped)
//   v2: naive one-thread-per-output
//   v3: v1 with 32x32 tiles (more blocks, less reuse)
//   v4: v1 + float4 staging of A/B chunks
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <vector>

#define TILE 64
#define RB 4
#define KD 16

__global__ void gg_rb_kernel(const float* __restrict__ A, const float* __restrict__ B,
                             const int* __restrict__ sched, float* __restrict__ C, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int g = sched[blockIdx.x * 3];
    int m0 = sched[blockIdx.x * 3 + 1];
    int mend = sched[blockIdx.x * 3 + 2];
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int row0 = m0 + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;
    const float* Bg = B + (size_t)g * K * N;
    float acc[RB][RB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;
    int num_k = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_k; t++) {
        int kbase = t * TILE;
        for (int i = 0; i < RB; i++) {
            int r = row0 + i;
            for (int j = 0; j < RB; j++) {
                int c = kbase + tx * RB + j;
                As[ty * RB + i][tx * RB + j] =
                    (r < mend && c < K) ? A[(size_t)r * K + c] : 0.0f;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 < N) ? Bg[(size_t)r2 * N + c2] : 0.0f;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++) {
            float ar[RB], br[RB];
            for (int i = 0; i < RB; i++) ar[i] = As[ty * RB + i][kk];
            for (int j = 0; j < RB; j++) br[j] = Bs[kk][tx * RB + j];
            for (int i = 0; i < RB; i++)
                for (int j = 0; j < RB; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < RB; i++) {
        int r = row0 + i;
        if (r >= mend) continue;
        for (int j = 0; j < RB; j++) {
            int c = col0 + j;
            if (c < N) C[(size_t)r * N + c] = acc[i][j];
        }
    }
}

__global__ void gg_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                const int* __restrict__ sched, float* __restrict__ C, int K,
                                int N, int blocks_per_chunk) {
    int chunk = blockIdx.x / blocks_per_chunk;
    int g = sched[chunk * 3];
    int m0 = sched[chunk * 3 + 1];
    int mend = sched[chunk * 3 + 2];
    long long work = (long long)(mend - m0) * N;
    int within = blockIdx.x % blocks_per_chunk;
    int nblocks = blocks_per_chunk;
    for (long long i = (long long)within * blockDim.x + threadIdx.x; i < work;
         i += (long long)nblocks * blockDim.x) {
        int m = m0 + (int)(i / N);
        int n = (int)(i % N);
        const float* Bg = B + (size_t)g * K * N;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += A[(size_t)m * K + k] * Bg[(size_t)k * N + n];
        C[(size_t)m * N + n] = acc;
    }
}

// v3: 32x32 tiles
#define TILE3 32
__global__ void gg_t32_kernel(const float* __restrict__ A, const float* __restrict__ B,
                              const int* __restrict__ sched, float* __restrict__ C, int K, int N) {
    __shared__ float As[TILE3][TILE3];
    __shared__ float Bs[TILE3][TILE3];
    int g = sched[blockIdx.x * 3];
    int m0 = sched[blockIdx.x * 3 + 1];
    int mend = sched[blockIdx.x * 3 + 2];
    int ty = threadIdx.y;  // 0..7
    int tx = threadIdx.x;  // 0..7
    int row0 = m0 + ty * 4;
    int col0 = blockIdx.y * TILE3 + tx * 4;
    const float* Bg = B + (size_t)g * K * N;
    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    int num_k = (K + TILE3 - 1) / TILE3;
    for (int t = 0; t < num_k; t++) {
        int kbase = t * TILE3;
        for (int i = 0; i < 4; i++) {
            int r = row0 + i;
            for (int j = 0; j < 4; j++) {
                int c = kbase + tx * 4 + j;
                As[ty * 4 + i][tx * 4 + j] = (r < mend && c < K) ? A[(size_t)r * K + c] : 0.0f;
            }
        }
        for (int i = 0; i < 4; i++) {
            int r2 = kbase + ty * 4 + i;
            for (int j = 0; j < 4; j++) {
                int c2 = col0 + j;
                Bs[ty * 4 + i][tx * 4 + j] = (r2 < K && c2 < N) ? Bg[(size_t)r2 * N + c2] : 0.0f;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < TILE3; kk++) {
            float ar[4], br[4];
            for (int i = 0; i < 4; i++) ar[i] = As[ty * 4 + i][kk];
            for (int j = 0; j < 4; j++) br[j] = Bs[kk][tx * 4 + j];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++) {
        int r = row0 + i;
        if (r >= mend) continue;
        for (int j = 0; j < 4; j++) {
            int c = col0 + j;
            if (c < N) C[(size_t)r * N + c] = acc[i][j];
        }
    }
}

int main() {
    const int G = 8, M_total = 8192, K = 1024, N = 2048;
    // unbalanced sizes like upstream
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uw(0.5f, 1.5f);
    std::vector<float> w(G);
    float wsum = 0;
    for (auto& x : w) x = uw(rng), wsum += x;
    std::vector<int> sizes(G);
    int acc = 0;
    for (int g = 0; g < G; g++) {
        sizes[g] = (int)((long long)(w[g] / wsum * M_total));
        acc += sizes[g];
    }
    sizes[G - 1] += M_total - acc;
    std::vector<int> off(G + 1, 0);
    for (int g = 0; g < G; g++) off[g + 1] = off[g] + sizes[g];

    size_t na = (size_t)M_total * K, nb = (size_t)G * K * N, nc = (size_t)M_total * N;
    std::uniform_real_distribution<float> u01(-1.f, 1.f);
    std::vector<float> A(na), B(nb);
    for (auto& v : A) v = u01(rng);
    for (auto& v : B) v = u01(rng);
    float *dA, *dB, *dC;
    int* dO;
    int* dS;
    cudaMalloc(&dA, na * 4);
    cudaMalloc(&dB, nb * 4);
    cudaMalloc(&dC, nc * 4);
    cudaMalloc(&dO, off.size() * 4);
    cudaMemcpy(dA, A.data(), na * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), nb * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dO, off.data(), off.size() * 4, cudaMemcpyHostToDevice);
    // build schedule on host (mirrors solve())
    std::vector<int> sched;
    for (int g = 0; g < G; g++)
        for (int m0 = off[g]; m0 < off[g + 1]; m0 += TILE) {
            sched.push_back(g);
            sched.push_back(m0);
            sched.push_back(off[g + 1]);
        }
    cudaMalloc(&dS, sched.size() * 4);
    cudaMemcpy(dS, sched.data(), sched.size() * 4, cudaMemcpyHostToDevice);
    int ntiles = (int)sched.size() / 3;

    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 20;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 3; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        double gflop = 2.0 * M_total * K * N / 1e9;
        printf("%-40s %.4f ms  (%.0f GFLOPS)\n", name, ms / iters, gflop / (ms / iters / 1000.0));
    };
    {
        dim3 grid(ntiles, (N + TILE - 1) / TILE);
        dim3 block(TILE / RB, TILE / RB);
        time("v1 regblock 64x64 (shipped)", [&](int) {
            gg_rb_kernel<<<grid, block>>>(dA, dB, dS, dC, K, N);
        });
    }
    {
        // naive schedule: one tile per group row-chunk of 256 for blocks
        std::vector<int> sched_n;
        for (int g = 0; g < G; g++)
            for (int m0 = off[g]; m0 < off[g + 1]; m0 += 256) {
                sched_n.push_back(g);
                sched_n.push_back(m0);
                sched_n.push_back(off[g + 1]);
            }
        int* dSn;
        cudaMalloc(&dSn, sched_n.size() * 4);
        cudaMemcpy(dSn, sched_n.data(), sched_n.size() * 4, cudaMemcpyHostToDevice);
        int nt_n = (int)sched_n.size() / 3;
        time("v2 naive one-thread-per-output", [&](int) {
            gg_naive_kernel<<<nt_n * 64, 256>>>(dA, dB, dSn, dC, K, N, 64);
        });
        (void)0;
        cudaFree(dSn);
    }
    {
        std::vector<int> sched3;
        for (int g = 0; g < G; g++)
            for (int m0 = off[g]; m0 < off[g + 1]; m0 += TILE3) {
                sched3.push_back(g);
                sched3.push_back(m0);
                sched3.push_back(off[g + 1]);
            }
        int* dS3;
        cudaMalloc(&dS3, sched3.size() * 4);
        cudaMemcpy(dS3, sched3.data(), sched3.size() * 4, cudaMemcpyHostToDevice);
        dim3 grid3((int)sched3.size() / 3, (N + TILE3 - 1) / TILE3);
        dim3 block3(TILE3 / 4, TILE3 / 4);
        time("v3 regblock 32x32", [&](int) {
            gg_t32_kernel<<<grid3, block3>>>(dA, dB, dS3, dC, K, N);
        });
        cudaFree(dS3);
    }
    return 0;
}
