// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Invert RGB channels of a BGRA/RGBA image in place; alpha (every 4th byte) unchanged.
// Bulk + tail (T59): the uint4 path (= 4 pixels, 16 bytes per thread) ALWAYS
// runs over the first npix/4*4 pixels when the buffer is 16B-aligned; a tiny
// tail kernel handles the remaining <4 pixels — the all-or-nothing
// `if (npix % 4 == 0)` gate is gone (a few leftover pixels never downgrade
// the whole image to scalar).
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

// scalar pixel tail: at most 3 pixels (image + n4*16 bytes onward)
__global__ void invert_tail_kernel(unsigned char* __restrict__ image, int n4, int npix) {
    int i = n4 * 4 + threadIdx.x;
    if (i < npix) {
        int base = i * 4;
        image[base + 0] = 255 - image[base + 0];
        image[base + 1] = 255 - image[base + 1];
        image[base + 2] = 255 - image[base + 2];
    }
}

// scalar whole-image path: only for a base pointer that isn't 16B-aligned
// (cudaMalloc always is; this is defensive)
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
    if (aligned) {
        int n4 = (int)(npix / 4);
        invert_f4_kernel<<<(n4 + 255) / 256, 256>>>((uint4*)image, n4);
        int rem = (int)(npix - (long long)n4 * 4);
        if (rem > 0)
            invert_tail_kernel<<<1, 4>>>(image, n4, (int)npix);
    } else {
        int total = (int)npix;
        invert_kernel<<<(total + 255) / 256, 256>>>(image, total);
    }
    cudaDeviceSynchronize();
}
