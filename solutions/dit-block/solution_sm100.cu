// sm100 variant: includes the arch-independent implementation.
// Compiled only for -arch=sm100 by harness/multiarch.sh.
#include "solution_common.cuh"

// No tensor path on this arch (mma.sync tf32 PTX is ptxas-rejected on
// sm_90; no H100/B200 on this box) — delegate everything to the
// CUDA-core implementation.
extern "C" void solve(const float* x, const float* c, const float* weights,
                      float* output, int batch_size, int seq_len) {
    dit_cuda_core_solve(x, c, weights, output, batch_size, seq_len, nullptr);
}
