// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
// Simple Inference (easy) — LeetGPU challenge 41.
//
// Upstream this is a PyTorch-language challenge: solve(input, model, output)
// where model is nn.Linear(in_features, out_features[, bias]) and the task is
// output = input @ weight.T + bias. There is no CUDA starter upstream (its
// signature carries torch.Tensor/nn.Module, which ctypes cannot marshal).
//
// We verify the equivalent CUDA computation locally: a linear-layer forward
// pass over a batch of rows, with an optional-bias flag. The site-side
// submission for this one problem would use the PyTorch track:
//   def solve(input, model, output): output.copy_(model(input))
//
// Local CUDA-equivalent signature:
//   solve(const float* input, const float* weight, const float* bias,
//         float* output, int batch, int in_features, int out_features)
// bias == nullptr means the layer has no bias. weight is row-major
// (out_features, in_features) exactly like nn.Linear.weight.
#include <cuda_runtime.h>

// regblock 32x32 output tile, 4x4 per thread (round-4 sweep winner:
// 0.0984 vs 0.6289 ms at the perf shape — 6.4x). Input and weight tiles
// staged in smem per K-chunk; bias added in the epilogue.
__global__ void __launch_bounds__(64)
linear_forward_regblock(const float* __restrict__ input, const float* __restrict__ weight,
                        const float* __restrict__ bias, float* __restrict__ output,
                        int batch, int in_features, int out_features) {
    __shared__ float xs[32][32 + 1];
    __shared__ float ws[32][32 + 4];
    int row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < in_features; k0 += 32) {
        for (int idx = tx + ty * 8; idx < 32 * 32; idx += 64) {
            int r = idx / 32, c = idx % 32;
            int gr = row0 + r, gc = k0 + c;
            xs[r][c] = (gr < batch && gc < in_features) ? input[(size_t)gr * in_features + gc] : 0.0f;
            int wrow = col0 + c, wcol = k0 + r;
            ws[c][r] = (wrow < out_features && wcol < in_features)
                     ? weight[(size_t)wrow * in_features + wcol] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk++) {
            float xr[4], wr[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) xr[i] = xs[ty * 4 + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; j++) wr[j] = ws[tx * 4 + j][kk];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += xr[i] * wr[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = row0 + ty * 4 + i, c = col0 + tx * 4 + j;
            if (r < batch && c < out_features) {
                float v = acc[i][j] + (bias ? bias[c] : 0.0f);
                output[(size_t)r * out_features + c] = v;
            }
        }
}

// thread-per-output scalar path (kept for degenerate shapes — the
// regblock grid degenerates to zero blocks if batch or out_features is 0)
__global__ void linear_forward(const float* input, const float* weight, const float* bias,
                               float* output, int batch, int in_features, int out_features) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < batch && col < out_features) {
        float acc = bias ? bias[col] : 0.0f;
        const float* w = weight + (size_t)col * in_features;
        const float* x = input + (size_t)row * in_features;
        for (int k = 0; k < in_features; k++) acc += x[k] * w[k];
        output[(size_t)row * out_features + col] = acc;
    }
}

extern "C" void solve(const float* input, const float* weight, const float* bias,
                      float* output, int batch, int in_features, int out_features) {
    if (batch > 0 && out_features > 0 && in_features > 0) {
        dim3 grid((out_features + 31) / 32, (batch + 31) / 32);
        linear_forward_regblock<<<grid, dim3(8, 8)>>>(input, weight, bias, output, batch,
                                                      in_features, out_features);
    } else {
        dim3 threadsPerBlock(16, 16);
        dim3 blocksPerGrid((out_features + 15) / 16, (batch + 15) / 16);
        linear_forward<<<blocksPerGrid, threadsPerBlock>>>(input, weight, bias, output, batch,
                                                           in_features, out_features);
    }
    cudaDeviceSynchronize();
}
