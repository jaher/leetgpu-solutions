// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Invert RGB channels of a BGRA/RGBA image in place; alpha (every 4th byte) unchanged.
// Vectorized: uint4 = 4 pixels (16 bytes) per thread when the buffer is 16B-aligned and
// npixels % 4 == 0; scalar fallback otherwise. Same coalescing, 4x fewer instructions.
__global__ void invert_f4_kernel(uint4* __restrict__ image, int n4) {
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

__global__ void invert_kernel(unsigned char* __restrict__ image, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        int base = i * 4;
        image[base + 0] = 255 - image[base + 0];
        image[base + 1] = 255 - image[base + 1];
        image[base + 2] = 255 - image[base + 2];
    }
}

// image is a device pointer (i.e. pointers to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    long long npix = (long long)width * height;
    bool aligned = (((uintptr_t)image) % 16) == 0;
    if (npix % 4 == 0 && aligned) {
        int n4 = (int)(npix / 4);
        invert_f4_kernel<<<(n4 + 255) / 256, 256>>>((uint4*)image, n4);
    } else {
        int total = (int)npix;
        invert_kernel<<<(total + 255) / 256, 256>>>(image, total);
    }
    cudaDeviceSynchronize();
}
