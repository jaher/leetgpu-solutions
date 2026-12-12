// Perf: ViT Patch Embedding — upstream perf shape B=64, C=3, H=W=224,
// P=16, D=768 (ViT-B/16): N=196, K=768 → GEMM 14.7 GFLOP.
// Variants:
//   v1: extract + regblock GEMM + finalize (3 kernels, shipped)
//   v2: v1 with the patch extraction fused into the GEMM's A-staging
//       (no patches buffer; A tile elements gathered from the image)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define TILE 64
#define RB 4

__global__ void extract_patches_kernel_benchv(const float* __restrict__ images,
                                       float* __restrict__ patches, int B, int C, int H, int Wi,
                                       int P, int gh, int gw) {
    long long K = (long long)C * P * P;
    long long N = (long long)gh * gw;
    long long total = (long long)B * N * K;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int pw = (int)(i % P);
        int ph = (int)((i / P) % P);
        int c = (int)((i / (P * P)) % C);
        long long bn = i / ((long long)C * P * P);
        int n = (int)(bn % N);
        int b = (int)(bn / N);
        int phh = n / gw;
        int pww = n % gw;
        patches[i] = images[(((size_t)b * C + c) * H + (size_t)phh * P + ph) * Wi +
                            (size_t)pww * P + pw];
    }
}

__global__ void gemm_bias_kernel_benchv(const float* __restrict__ A, const float* __restrict__ Wt,
                                 const float* __restrict__ bias, float* __restrict__ Cbuf, int M,
                                 int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row0 = blockIdx.x * TILE + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;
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
                As[ty * RB + i][tx * RB + j] = (r < M && c < K) ? A[(size_t)r * K + c] : 0.0f;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 < N) ? Wt[(size_t)c2 * K + r2] : 0.0f;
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
        if (r >= M) continue;
        for (int j = 0; j < RB; j++) {
            int c = col0 + j;
            if (c < N) Cbuf[(size_t)r * N + c] = acc[i][j] + bias[c];
        }
    }
}

// v2: gather A tiles directly from the image (no patches buffer).
// A[r, k]: r = b*N + n; k = c*P*P + ph*P + pw; source =
// images[b, c, phh*P+ph, pww*P+pw].
__global__ void gemm_fused_kernel(const float* __restrict__ images, const float* __restrict__ Wt,
                                  const float* __restrict__ bias, float* __restrict__ Cbuf, int B,
                                  int C, int H, int Wi, int P, int gh, int gw, int N, int D) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int K = C * P * P;
    int ty = threadIdx.y, tx = threadIdx.x;
    int row0 = blockIdx.x * TILE + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;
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
                float av = 0.0f;
                if (r < B * N && c < K) {
                    int pw = c % P;
                    int ph = (c / P) % P;
                    int ci = c / (P * P);
                    int n = r % N;
                    int b = r / N;
                    int phh = n / gw, pww = n % gw;
                    av = images[(((size_t)b * C + ci) * H + (size_t)phh * P + ph) * Wi +
                                (size_t)pww * P + pw];
                }
                As[ty * RB + i][tx * RB + j] = av;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 < D) ? Wt[(size_t)c2 * K + r2] : 0.0f;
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
        if (r >= B * N) continue;
        for (int j = 0; j < RB; j++) {
            int c = col0 + j;
            if (c < D) Cbuf[(size_t)r * D + c] = acc[i][j] + bias[c];
        }
    }
}

__global__ void finalize_kernel_benchv(const float* __restrict__ tokens, const float* __restrict__ cls,
                                const float* __restrict__ pos, float* __restrict__ output, int B,
                                int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * (N + 1) * D;
    if (i >= total) return;
    int d = (int)(i % D);
    long long bn = i / D;
    int n = (int)(bn % (N + 1));
    int b = (int)(bn / (N + 1));
    float tok = (n == 0) ? cls[d] : tokens[((size_t)b * N + (n - 1)) * D + d];
    output[i] = tok + pos[(size_t)n * D + d];
}

int main() {
    const int B = 64, C = 3, H = 224, Wi = 224, P = 16, D = 768;
    int gh = H / P, gw = Wi / P;
    long long N = (long long)gh * gw, K = (long long)C * P * P;
    size_t nim = (size_t)B * C * H * Wi, nw = (size_t)D * K;
    size_t npatch = (size_t)B * N * K, no = (size_t)B * (N + 1) * D;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> IM(nim), W(nw), bias(D), cls(D), pos((size_t)(N + 1) * D);
    for (auto& v : IM) v = u(rng);
    for (auto& v : W) v = u(rng) * 0.1f;
    for (auto& v : bias) v = u(rng) * 0.1f;
    for (auto& v : cls) v = u(rng) * 0.1f;
    for (auto& v : pos) v = u(rng) * 0.1f;
    float *dIM, *dW, *dB, *dC, *dP, *dO, *dPATCH, *dTOK;
    cudaMalloc(&dIM, nim * 4); cudaMalloc(&dW, nw * 4); cudaMalloc(&dB, D * 4);
    cudaMalloc(&dC, D * 4); cudaMalloc(&dP, pos.size() * 4); cudaMalloc(&dO, no * 4);
    cudaMalloc(&dPATCH, npatch * 4); cudaMalloc(&dTOK, (size_t)B * N * D * 4);
    cudaMemcpy(dIM, IM.data(), nim * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, W.data(), nw * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, bias.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, cls.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dP, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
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
    time("v1 extract + gemm + finalize (shipped)", [&](int) {
        extract_patches_kernel_benchv<<<65535, 256>>>(dIM, dPATCH, B, C, H, Wi, P, gh, gw);
        dim3 grid((unsigned)((B * N + TILE - 1) / TILE), (unsigned)((D + TILE - 1) / TILE));
        dim3 block(TILE / RB, TILE / RB);
        gemm_bias_kernel_benchv<<<grid, block>>>(dPATCH, dW, dB, dTOK, (int)(B * N), D, (int)K);
        finalize_kernel_benchv<<<(unsigned)((no + 255) / 256), 256>>>(dTOK, dC, dP, dO, B, (int)N, D);
    });
    time("v2 fused-extract gemm + finalize", [&](int) {
        dim3 grid((unsigned)((B * N + TILE - 1) / TILE), (unsigned)((D + TILE - 1) / TILE));
        dim3 block(TILE / RB, TILE / RB);
        gemm_fused_kernel<<<grid, block>>>(dIM, dW, dB, dTOK, B, C, H, Wi, P, gh, gw, (int)N, D);
        finalize_kernel_benchv<<<(unsigned)((no + 255) / 256), 256>>>(dTOK, dC, dP, dO, B, (int)N, D);
    });
    // cross-check
    {
        std::vector<float> o1(no), o2(no);
        extract_patches_kernel_benchv<<<65535, 256>>>(dIM, dPATCH, B, C, H, Wi, P, gh, gw);
        dim3 grid((unsigned)((B * N + TILE - 1) / TILE), (unsigned)((D + TILE - 1) / TILE));
        dim3 block(TILE / RB, TILE / RB);
        gemm_bias_kernel_benchv<<<grid, block>>>(dPATCH, dW, dB, dTOK, (int)(B * N), D, (int)K);
        finalize_kernel_benchv<<<(unsigned)((no + 255) / 256), 256>>>(dTOK, dC, dP, dO, B, (int)N, D);
        cudaMemcpy(o1.data(), dO, no * 4, cudaMemcpyDeviceToHost);
        gemm_fused_kernel<<<grid, block>>>(dIM, dW, dB, dTOK, B, C, H, Wi, P, gh, gw, (int)N, D);
        finalize_kernel_benchv<<<(unsigned)((no + 255) / 256), 256>>>(dTOK, dC, dP, dO, B, (int)N, D);
        cudaMemcpy(o2.data(), dO, no * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < no; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2 max diff: %g\n", maxd);
    }
    return 0;
}
