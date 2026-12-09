// sm_90 variant: CUDA-core path only. Compiled for -arch=sm_90a by
// harness/multiarch.sh (compile-only target — no H100 on this box).
// tf32 mma.sync PTX is ptxas-rejected on sm_90 (family-wide finding, CUDA
// 13.0), so the round-21 3xTF32 tensor path has no carrier here — every
// shape routes to the arch-independent CUDA-core fallback
// (dca_cuda_core_solve in solution_common.cuh).
#include "solution_common.cuh"

extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int seq_len, int d_model, float gamma) {
    dca_cuda_core_solve(Q, K, V, output, seq_len, d_model, gamma);
}
