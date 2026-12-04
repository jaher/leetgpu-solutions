// Variant bench for color-inversion (measurement harness, not shipped).
//   v0: shipped uint4 bulk (256 thr) + tail
//   v1: 2x uint4 per thread (ILP)
//   v2: threads=512
//   v3: persistent grid
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

__global__ void v0_kernel(uint4* __restrict__ image, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        uint4 p = image[i];
        p.x = (p.x & 0xFF000000u) | ((~p.x) & 0x00FFFFFFu);
        p.y = (p.y & 0xFF000000u) | ((~p.y) & 0x00FFFFFFu);
        p.z = (p.z & 0xFF000000u) | ((~p.z) & 0x00FFFFFFu);
        p.w = (p.w & 0xFF000000u) | ((~p.w) & 0x00FFFFFFu);
        image[i] = p;
    }
}
__global__ void v1_kernel(uint4* __restrict__ image, int n4) {
    int i0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int i = i0 + k;
        if (i < n4) {
            uint4 p = image[i];
            p.x = (p.x & 0xFF000000u) | ((~p.x) & 0x00FFFFFFu);
            p.y = (p.y & 0xFF000000u) | ((~p.y) & 0x00FFFFFFu);
            p.z = (p.z & 0xFF000000u) | ((~p.z) & 0x00FFFFFFu);
            p.w = (p.w & 0xFF000000u) | ((~p.w) & 0x00FFFFFFu);
            image[i] = p;
        }
    }
}
__global__ void v3_kernel(uint4* __restrict__ image, int n4) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        uint4 p = image[i];
        p.x = (p.x & 0xFF000000u) | ((~p.x) & 0x00FFFFFFu);
        p.y = (p.y & 0xFF000000u) | ((~p.y) & 0x00FFFFFFu);
        p.z = (p.z & 0xFF000000u) | ((~p.z) & 0x00FFFFFFu);
        p.w = (p.w & 0xFF000000u) | ((~p.w) & 0x00FFFFFFu);
        image[i] = p;
    }
}
int main() {
    int W = 4096, H = 5120;
    int npix = W * H, n4 = npix / 4;
    size_t bytes = (size_t)npix * 4;
    std::vector<unsigned char> img(bytes);
    std::mt19937 rng(11);
    for (auto& b : img) b = (unsigned char)(rng() & 0xFF);
    unsigned char* d_img;
    cudaMalloc(&d_img, bytes);
    cudaMemcpy(d_img, img.data(), bytes, cudaMemcpyHostToDevice);
    double gb = 2.0 * bytes / 1e9;   // read + write
    auto run = [&](const char* name, void (*fn)(uint4*, int, int, int), int blocks, int threads) {
        cudaMemcpy(d_img, img.data(), bytes, cudaMemcpyHostToDevice);
        fn((uint4*)d_img, n4, blocks, threads);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  %-26s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
        // verify: invert twice = identity
        fn((uint4*)d_img, n4, blocks, threads);
        cudaDeviceSynchronize();
        std::vector<unsigned char> back(bytes);
        cudaMemcpy(back.data(), d_img, bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t k = 0; k < bytes; k++) if (back[k] != img[k]) bad++;
        float best = 1e9f;
        for (int run2 = 0; run2 < 3; run2++)
            for (int r = 0; r < 5; r++) {
                cudaMemcpy(d_img, img.data(), bytes, cudaMemcpyHostToDevice);
                cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
                cudaEventRecord(t0);
                fn((uint4*)d_img, n4, blocks, threads);
                cudaEventRecord(t1); cudaEventSynchronize(t1);
                float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
            }
        printf("  %-26s %8.4f ms  (%7.1f GB/s) double-invert bad=%d\n", name, best, gb / (best / 1e3), bad);
    };
    auto f0 = [](uint4* im, int n, int blocks, int threads) {
        v0_kernel<<<(n + threads - 1) / threads, threads>>>(im, n);
        cudaDeviceSynchronize();
    };
    auto f1 = [](uint4* im, int n, int blocks, int threads) {
        v1_kernel<<<((n / 2) + threads - 1) / threads, threads>>>(im, n);
        cudaDeviceSynchronize();
    };
    auto f2 = [](uint4* im, int n, int blocks, int threads) {
        v0_kernel<<<(n + threads - 1) / threads, threads>>>(im, n);
        cudaDeviceSynchronize();
    };
    auto f3 = [](uint4* im, int n, int blocks, int threads) {
        v3_kernel<<<blocks, threads>>>(im, n);
        cudaDeviceSynchronize();
    };
    run("v0 shipped (256thr, 1x u4)", f0, 0, 256);
    run("v1 2x uint4 ILP", f1, 0, 256);
    run("v2 threads=512", f2, 0, 512);
    run("v3 persistent 98 blocks", f3, 98, 256);
    run("v3b persistent 196 blocks", f3, 196, 256);
    cudaFree(d_img);
    return 0;
}
