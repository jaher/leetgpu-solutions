// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Invert RGB channels of a BGRA/RGBA image in place; alpha (every 4th byte) unchanged.
// Single-launch bulk+tail (T59 revised): the uint4 path (= 4 pixels, 16 bytes
// per thread) covers the first npix/4*4 pixels and block 0's first 4 threads
// fold in the <=3 leftover pixels. The previous form launched a separate 1x4
// tail kernel whenever npix % 4 != 0; at 1023x1023 (npix = 1046529, rem = 1)
// that second launch is ~14% of wall (0.0116 -> 0.0100 ms) and costs nothing
// at npix % 4 == 0 (0.639 vs 0.641 ms, inside noise), so it is removed rather
// than hidden behind a CUDA graph. A graph cannot help here: round 24 measured
// a captured single-kernel replay at 0.00177 ms against 0.00166 ms for the raw
// launch — replay is SLOWER than a launch on this part.
__global__ void invert_f4_kernel(unsigned char* __restrict__ image, int n4, int npix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        uint4 p = ((uint4*)image)[i];
        p.x = (p.x & 0xFF000000u) | ((~p.x) & 0x00FFFFFFu);
        p.y = (p.y & 0xFF000000u) | ((~p.y) & 0x00FFFFFFu);
        p.z = (p.z & 0xFF000000u) | ((~p.z) & 0x00FFFFFFu);
        p.w = (p.w & 0xFF000000u) | ((~p.w) & 0x00FFFFFFu);
        ((uint4*)image)[i] = p;
    }
    // <=3 leftover pixels, handled by block 0's first 4 threads.
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        int j = n4 * 4 + threadIdx.x;
        if (j < npix) {
            int base = j * 4;
            image[base + 0] = 255 - image[base + 0];
            image[base + 1] = 255 - image[base + 1];
            image[base + 2] = 255 - image[base + 2];
        }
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
        // max(1, ...): when n4 == 0 (npix < 4) the bulk path is empty but the
        // tail still has to run, so the grid must never be zero-sized.
        int blocks = (n4 + 255) / 256;
        if (blocks == 0) blocks = 1;
        invert_f4_kernel<<<blocks, 256>>>(image, n4, (int)npix);
    } else {
        int total = (int)npix;
        invert_kernel<<<(total + 255) / 256, 256>>>(image, total);
    }
    cudaDeviceSynchronize();
}
