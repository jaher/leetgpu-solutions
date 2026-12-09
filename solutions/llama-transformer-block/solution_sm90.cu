// sm90 variant: includes the arch-independent implementation.
// The tf32 mma.sync tensor path is sm_121-only (ptxas rejects the tf32
// mma on sm_90a — the multi-head-cross-attention round-18 finding), so
// this arch runs the CUDA-core kernels for every shape.
// Compiled only for -arch=sm_90a by harness/multiarch.sh.
#include "solution_common.cuh"

extern "C" void solve(const float* x, const float* weights, const float* cos,
                      const float* sin, float* output, int seq_len) {
    llama_cuda_core_solve(x, weights, cos, sin, output, seq_len, nullptr);
}
