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

__global__ void linear_forward(const float* input, const float* weight, const float* bias,
                               float* output, int batch, int in_features,
                               int out_features) {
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
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((out_features + 15) / 16, (batch + 15) / 16);
    linear_forward<<<blocksPerGrid, threadsPerBlock>>>(input, weight, bias, output, batch,
                                                       in_features, out_features);
    cudaDeviceSynchronize();
}
