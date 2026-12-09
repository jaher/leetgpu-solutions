// sm90 variant: includes the arch-independent implementation.
// mma.sync tf32 PTX is ptxas-rejected on sm_90 (no H100 on this box to
// test a wgmma path either) — solve() is the exact fp32 CUDA-core
// regblock from solution_common.cuh.
#include "solution_common.cuh"

extern "C" void solve(const float* x, const float* gamma, const float* beta, const float* W,
                      const float* bias, float* y, int M, int K, int N, float eps) {
    ln_cuda_core_solve(x, gamma, beta, W, bias, y, M, K, N, eps);
}
