// sm90 variant: includes the arch-independent implementation. The tf32
// mma.sync tensor path is sm_121-only (ptxas rejects the tf32 mma on
// sm_90a — the multi-head-cross-attention round-18 finding), so this arch
// runs the CUDA-core kernels for every shape.
// Compiled only for -arch=sm_90a by harness/multiarch.sh.
#include "solution_common.cuh"

extern "C" void solve(const float* Q, const float* K_cache,
                      const float* V_cache, const float* K_tree,
                      const float* V_tree, const int* parents, float* output,
                      int P, int T, int H, int D) {
    unsigned long long* d_mask = sta_alloc_mask(parents, T);
    sta_cuda_core_solve(Q, K_cache, V_cache, K_tree, V_tree, parents,
                        output, P, T, H, D, d_mask);
}
