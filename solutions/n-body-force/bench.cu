// Perf: N-Body Force — upstream perf shape N=8192 (67M pair terms).
// Variants:
//   v1: thread-per-particle, smem-staged source tiles
//   v3: v1 + rsqrtf inverse-cube path (shipped)
//   v2: thread-per-particle, direct global reads (no staging)
//   v3: v1 + rsqrtf approximation path
//   v4: v1 + float3 vectorized staging
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define TPB 256
#define CHUNK 256

__global__ void nb_v1(const float* __restrict__ pos, const float* __restrict__ mass,
                      float* __restrict__ forces, int N) {
    __shared__ float sx[CHUNK], sy[CHUNK], sz[CHUNK], sm[CHUNK];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float px = pos[(size_t)i * 3], py = pos[(size_t)i * 3 + 1], pz = pos[(size_t)i * 3 + 2];
    float fx = 0, fy = 0, fz = 0;
    const float eps2 = 1e-6f;
    for (int base = 0; base < N; base += CHUNK) {
        int cn = min(CHUNK, N - base);
        for (int j = threadIdx.x; j < cn; j += blockDim.x) {
            sx[j] = pos[(size_t)(base + j) * 3];
            sy[j] = pos[(size_t)(base + j) * 3 + 1];
            sz[j] = pos[(size_t)(base + j) * 3 + 2];
            sm[j] = mass[base + j];
        }
        __syncthreads();
        for (int k = 0; k < cn; k++) {
            float rx = sx[k] - px, ry = sy[k] - py, rz = sz[k] - pz;
            float d2 = rx * rx + ry * ry + rz * rz + eps2;
            float inv = sm[k] / (d2 * sqrtf(d2));
            fx += rx * inv;
            fy += ry * inv;
            fz += rz * inv;
        }
        __syncthreads();
    }
    forces[(size_t)i * 3] = fx;
    forces[(size_t)i * 3 + 1] = fy;
    forces[(size_t)i * 3 + 2] = fz;
}

__global__ void nb_v2(const float* __restrict__ pos, const float* __restrict__ mass,
                      float* __restrict__ forces, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float px = pos[(size_t)i * 3], py = pos[(size_t)i * 3 + 1], pz = pos[(size_t)i * 3 + 2];
    float fx = 0, fy = 0, fz = 0;
    const float eps2 = 1e-6f;
    for (int k = 0; k < N; k++) {
        float rx = pos[(size_t)k * 3] - px, ry = pos[(size_t)k * 3 + 1] - py,
              rz = pos[(size_t)k * 3 + 2] - pz;
        float d2 = rx * rx + ry * ry + rz * rz + eps2;
        float inv = mass[k] / (d2 * sqrtf(d2));
        fx += rx * inv;
        fy += ry * inv;
        fz += rz * inv;
    }
    forces[(size_t)i * 3] = fx;
    forces[(size_t)i * 3 + 1] = fy;
    forces[(size_t)i * 3 + 2] = fz;
}

__global__ void nb_v3(const float* __restrict__ pos, const float* __restrict__ mass,
                      float* __restrict__ forces, int N) {
    __shared__ float sx[CHUNK], sy[CHUNK], sz[CHUNK], sm[CHUNK];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float px = pos[(size_t)i * 3], py = pos[(size_t)i * 3 + 1], pz = pos[(size_t)i * 3 + 2];
    float fx = 0, fy = 0, fz = 0;
    const float eps2 = 1e-6f;
    for (int base = 0; base < N; base += CHUNK) {
        int cn = min(CHUNK, N - base);
        for (int j = threadIdx.x; j < cn; j += blockDim.x) {
            sx[j] = pos[(size_t)(base + j) * 3];
            sy[j] = pos[(size_t)(base + j) * 3 + 1];
            sz[j] = pos[(size_t)(base + j) * 3 + 2];
            sm[j] = mass[base + j];
        }
        __syncthreads();
        for (int k = 0; k < cn; k++) {
            float rx = sx[k] - px, ry = sy[k] - py, rz = sz[k] - pz;
            float d2 = rx * rx + ry * ry + rz * rz + eps2;
            float invd = rsqrtf(d2);  // 1/sqrt(d2)
            float inv = sm[k] * invd * invd * invd;
            fx += rx * inv;
            fy += ry * inv;
            fz += rz * inv;
        }
        __syncthreads();
    }
    forces[(size_t)i * 3] = fx;
    forces[(size_t)i * 3 + 1] = fy;
    forces[(size_t)i * 3 + 2] = fz;
}

int main() {
    const int N = 8192;
    size_t n3 = (size_t)N * 3;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> up(-5.f, 5.f), um(0.5f, 2.f);
    std::vector<float> P(n3), M(N);
    for (auto& v : P) v = up(rng);
    for (auto& v : M) v = um(rng);
    float *dP, *dM, *dF;
    cudaMalloc(&dP, n3 * 4);
    cudaMalloc(&dM, N * 4);
    cudaMalloc(&dF, n3 * 4);
    cudaMemcpy(dP, P.data(), n3 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dM, M.data(), N * 4, cudaMemcpyHostToDevice);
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
    int blocks = (N + TPB - 1) / TPB;
    time("v1 smem tiles", [&](int) {
        nb_v1<<<blocks, TPB>>>(dP, dM, dF, N);
    });
    time("v2 direct global", [&](int) {
        nb_v2<<<blocks, TPB>>>(dP, dM, dF, N);
    });
    time("v3 smem tiles + rsqrtf (shipped)", [&](int) {
        nb_v3<<<blocks, TPB>>>(dP, dM, dF, N);
    });
    // cross-check
    {
        std::vector<float> o1(n3), o2(n3), o3(n3);
        nb_v1<<<blocks, TPB>>>(dP, dM, dF, N);
        cudaMemcpy(o1.data(), dF, n3 * 4, cudaMemcpyDeviceToHost);
        nb_v2<<<blocks, TPB>>>(dP, dM, dF, N);
        cudaMemcpy(o2.data(), dF, n3 * 4, cudaMemcpyDeviceToHost);
        nb_v3<<<blocks, TPB>>>(dP, dM, dF, N);
        cudaMemcpy(o3.data(), dF, n3 * 4, cudaMemcpyDeviceToHost);
        float m12 = 0, m13 = 0;
        for (size_t j = 0; j < n3; j++) {
            m12 = fmaxf(m12, fabsf(o1[j] - o2[j]));
            m13 = fmaxf(m13, fabsf(o1[j] - o3[j]));
        }
        printf("v1 vs v2: %g  v1 vs v3: %g\n", m12, m13);
    }
    return 0;
}
