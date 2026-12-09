// sm100 variant: includes the arch-independent implementation.
// No tcgen05 on this toolchain for the GB10-family kernels (headers are
// tcgen05-only, ptxas rejects mma.sync tf32 here) — solve() is the exact
// fp32 CUDA-core regblock from solution_common.cuh.
#include "solution_common.cuh"

extern "C" void solve(const float* x, const float* gamma, const float* beta, const float* W,
                      const float* bias, float* y, int M, int K, int N, float eps) {
    ln_cuda_core_solve(x, gamma, beta, W, bias, y, M, K, N, eps);
}
