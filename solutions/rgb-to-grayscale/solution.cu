#include <cuda_runtime.h>

// gray = 0.299*R + 0.587*G + 0.114*B, input packed as (height, width, 3)
__global__ void rgb_to_grayscale_kernel(const float* input, float* output, int width,
                                        int height) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * height) {
        int base = i * 3;
        output[i] = 0.299f * input[base + 0] + 0.587f * input[base + 1] +
                    0.114f * input[base + 2];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int width, int height) {
    int total_pixels = width * height;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total_pixels + threadsPerBlock - 1) / threadsPerBlock;

    rgb_to_grayscale_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, width, height);
    cudaDeviceSynchronize();
}
