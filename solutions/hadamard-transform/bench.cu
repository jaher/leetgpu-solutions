// Perf: Hadamard Transform — upstream perf shape B=8192, N=4096.
// Variants:
//   v1: block-per-row, smem-resident FWHT
//   v4: v1 + float4 load/store (shipped)
//   v2: global-memory in-place FWHT (12 passes over DRAM)
//   v3: v1 with 512 threads/block
//   v4: block-per-row, float4 load/store of the row
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__global__ void fwht_smem(const float* __restrict__ input, float* __restrict__ output, int B,
                          int N) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    if (row >= B) return;
    const float* in = input + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) sx[j] = in[j];
    __syncthreads();
    for (int h = 1; h < N; h <<= 1) {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            int blk = (j / (2 * h)) * (2 * h);
            int off = j % (2 * h);
            if (off < h) {
                float a = sx[blk + off];
                float b = sx[blk + off + h];
                sx[blk + off] = a + b;
                sx[blk + off + h] = a - b;
            }
        }
        __syncthreads();
    }
    float scale = rsqrtf((float)N);
    float* out = output + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) out[j] = sx[j] * scale;
}

// v2: global in-place — operates directly on a scratch global buffer
__global__ void fwht_global(const float* __restrict__ input, float* __restrict__ scratch,
                            float* __restrict__ output, int B, int N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * N;
    if (i >= total) return;
    scratch[i] = input[i];
    __syncthreads();  // not a real global sync; each block handles only its
                      // own elements — WRONG for cross-block pairs. This
                      // variant therefore uses one block per row too.
    int row = blockIdx.x;
    const float* in = input + (size_t)row * N;
    float* sc = scratch + (size_t)row * N;
    float* out = output + (size_t)row * N;
    int tid = threadIdx.x;
    for (int j = tid; j < N; j += blockDim.x) sc[j] = in[j];
    __syncthreads();
    // global passes (each pass reads+writes the full row from DRAM/L2)
    for (int h = 1; h < N; h <<= 1) {
        for (int j = tid; j < N; j += blockDim.x) {
            int blk = (j / (2 * h)) * (2 * h);
            int off = j % (2 * h);
            if (off < h) {
                float a = sc[blk + off];
                float b = sc[blk + off + h];
                sc[blk + off] = a + b;
                sc[blk + off + h] = a - b;
            }
        }
        __syncthreads();
    }
    float scale = rsqrtf((float)N);
    for (int j = tid; j < N; j += blockDim.x) out[j] = sc[j] * scale;
}

// v4: float4 load/store
__global__ void fwht_f4(const float* __restrict__ input, float* __restrict__ output, int B,
                        int N) {
    extern __shared__ float sx[];
    int row = blockIdx.x;
    if (row >= B) return;
    const float4* in4 = (const float4*)(input + (size_t)row * N);
    float4* sx4 = (float4*)sx;
    int n4 = N / 4;
    for (int j = threadIdx.x; j < n4; j += blockDim.x) sx4[j] = in4[j];
    __syncthreads();
    for (int h = 1; h < N; h <<= 1) {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            int blk = (j / (2 * h)) * (2 * h);
            int off = j % (2 * h);
            if (off < h) {
                float a = sx[blk + off];
                float b = sx[blk + off + h];
                sx[blk + off] = a + b;
                sx[blk + off + h] = a - b;
            }
        }
        __syncthreads();
    }
    float scale = rsqrtf((float)N);
    float4* out4 = (float4*)(output + (size_t)row * N);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        float4 v = sx4[j];
        out4[j] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
}

int main() {
    const int B = 8192, N = 4096;
    size_t n = (size_t)B * N;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> I(n);
    for (auto& v : I) v = u(rng);
    float *dI, *dO, *dS;
    cudaMalloc(&dI, n * 4);
    cudaMalloc(&dO, n * 4);
    cudaMalloc(&dS, n * 4);
    cudaMemcpy(dI, I.data(), n * 4, cudaMemcpyHostToDevice);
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
        printf("%-40s %.4f ms\n", name, ms / iters);
    };
    size_t smem = (size_t)N * 4;
    cudaFuncSetAttribute(fwht_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(fwht_f4, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    time("v1 smem 256thr", [&](int) {
        fwht_smem<<<B, 256, smem>>>(dI, dO, B, N);
    });
    time("v3 smem 512thr", [&](int) {
        fwht_smem<<<B, 512, smem>>>(dI, dO, B, N);
    });
    time("v4 smem + float4 io (shipped)", [&](int) {
        fwht_f4<<<B, 256, smem>>>(dI, dO, B, N);
    });
    time("v5 float4 io + 512thr", [&](int) {
        fwht_f4<<<B, 512, smem>>>(dI, dO, B, N);
    });
    // cross-check
    {
        std::vector<float> o1(n), o2(n);
        fwht_smem<<<B, 256, smem>>>(dI, dO, B, N);
        cudaMemcpy(o1.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        fwht_f4<<<B, 256, smem>>>(dI, dO, B, N);
        cudaMemcpy(o2.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v4 max diff: %g\n", maxd);
    }
    (void)dS;
    return 0;
}
