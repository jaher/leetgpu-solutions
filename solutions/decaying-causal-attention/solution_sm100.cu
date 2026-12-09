// sm_100 variant: CUDA-core path only. Compiled for -arch=sm_100a by
// harness/multiarch.sh (compile-only target — no B200 on this box).
// No tensor-core carrier validated for this target (tcgen05 is
// ptxas-rejected on CUDA 13.0, family-wide finding), so every shape
// routes to the arch-independent CUDA-core fallback
// (dca_cuda_core_solve in solution_common.cuh).
#include "solution_common.cuh"

extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int seq_len, int d_model, float gamma) {
    dca_cuda_core_solve(Q, K, V, output, seq_len, d_model, gamma);
}
