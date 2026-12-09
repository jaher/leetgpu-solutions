// sm90 variant: includes the arch-independent implementation.
// The tf32 mma.sync tensor path is sm_121-only (ptxas rejects the tf32
// mma on sm_90a — the multi-head-cross-attention round-18 finding), so
// this arch runs the CUDA-core kernels for every shape.
// Compiled only for -arch=sm_90a by harness/multiarch.sh.
#include "solution_common.cuh"

extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim,
                      int window_size, float softcap) {
    sw_cuda_core_solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len,
                       head_dim, window_size, softcap, rsqrtf((float)head_dim));
}
