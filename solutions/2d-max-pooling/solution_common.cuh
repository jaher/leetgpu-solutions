// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// 2D max pooling (LeetGPU #42): NCHW layout, kernel_size x kernel_size
// windows, given stride and zero padding. H_out = (H+2p-k)//s + 1.
// Padding uses -inf (torch max_pool2d pads with -inf effectively; with
// padding>0 torch uses -inf implicit fill).
//
// Design: one thread per output element; each thread walks its kernel
// window. Coalesced along W. Perf shape: N=4, C=64, H=W=256, k=3, s=2, p=1.
__global__ void maxpool2d_kernel(const float* input, float* output, int N, int C, int H, int W,
                                 int k, int stride, int padding, int H_out, int W_out) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * H_out * W_out;
    long long grid_stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += grid_stride) {
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / ((long long)W_out * H_out)) % C;
        int n = idx / ((long long)C * W_out * H_out);

        float mx = -INFINITY;
        int h0 = h_out * stride - padding;
        int w0 = w_out * stride - padding;
        const float* plane = input + ((size_t)n * C + c) * H * W;
        for (int i = 0; i < k; i++) {
            int h = h0 + i;
            if (h < 0 || h >= H) continue;
            const float* row = plane + (size_t)h * W;
            for (int j = 0; j < k; j++) {
                int w = w0 + j;
                if (w < 0 || w >= W) continue;
                float v = row[w];
                if (v > mx) mx = v;
            }
        }
        output[idx] = mx;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N, int C, int H, int W,
                      int kernel_size, int stride, int padding) {
    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;
    long long total = (long long)N * C * H_out * W_out;
    int blocks = (int)((total + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    maxpool2d_kernel<<<blocks, 256>>>(input, output, N, C, H, W, kernel_size, stride, padding,
                                      H_out, W_out);
    cudaDeviceSynchronize();
}
