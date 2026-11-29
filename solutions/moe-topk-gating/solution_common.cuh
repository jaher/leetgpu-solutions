// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// MoE Top-K Gating (LeetGPU #67): per row of (M, E) logits, select the k
// largest, softmax over them, write weights (M,k) and original indices
// (M,k) int32. torch.topk returns values in DESCENDING order; ties break
// by lower index first (torch.topk on CUDA is stable for equal values in
// the same way — the harness compares against torch.topk exactly, and the
// reference generator uses randn so exact ties are measure-zero; k<=4).
//
// Design: one block per row (E up to 64 in the perf shape; functional up to
// 64). Each thread scans the row keeping a register-resident top-k list
// (k <= 4 typical, MAX_K 8), insertion like top-k-selection. Then softmax
// over the k values (max-shift), write out.
#define MAX_K 8
#define MAX_THREADS 256

__global__ void moe_gate_kernel(const float* logits, float* weights, int* indices, int M, int E,
                                int k) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const float* lg = logits + (size_t)row * E;

    // every thread keeps its own top-k over its strided subset
    float my_val[MAX_K];
    int my_idx[MAX_K];
    int n = 0;
    for (int i = tid; i < E; i += blockDim.x) {
        float v = lg[i];
        if (n == k) {
            if (!(v > my_val[k - 1])) continue;
            // drop tail, insert
            int pos = k - 1;
            while (pos > 0 && my_val[pos - 1] < v) {
                my_val[pos] = my_val[pos - 1];
                my_idx[pos] = my_idx[pos - 1];
                pos--;
            }
            my_val[pos] = v;
            my_idx[pos] = i;
        } else {
            int pos = n;
            while (pos > 0 && my_val[pos - 1] < v) {
                my_val[pos] = my_val[pos - 1];
                my_idx[pos] = my_idx[pos - 1];
                pos--;
            }
            my_val[pos] = v;
            my_idx[pos] = i;
            n++;
        }
    }

    // merge: thread 0 gathers all candidates via shared memory
    __shared__ float s_val[MAX_THREADS * MAX_K];
    __shared__ int s_idx[MAX_THREADS * MAX_K];
    __shared__ int s_count[MAX_THREADS];
    s_count[tid] = n;
    for (int i = 0; i < n; i++) {
        s_val[tid * MAX_K + i] = my_val[i];
        s_idx[tid * MAX_K + i] = my_idx[i];
    }
    __syncthreads();

    if (tid == 0) {
        // selection: k rounds of max over all candidates (ties: lowest index)
        for (int out_i = 0; out_i < k; out_i++) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int t = 0; t < blockDim.x; t++) {
                for (int i = 0; i < s_count[t]; i++) {
                    float v = s_val[t * MAX_K + i];
                    int ix = s_idx[t * MAX_K + i];
                    if (v > bv || (v == bv && ix < bi)) {
                        bv = v;
                        bi = ix;
                    }
                }
            }
            // remove the winner
            for (int t = 0; t < blockDim.x; t++) {
                for (int i = 0; i < s_count[t]; i++) {
                    if (s_idx[t * MAX_K + i] == bi) {
                        for (int j = i; j < s_count[t] - 1; j++) {
                            s_val[t * MAX_K + j] = s_val[t * MAX_K + j + 1];
                            s_idx[t * MAX_K + j] = s_idx[t * MAX_K + j + 1];
                        }
                        s_count[t]--;
                        goto removed;
                    }
                }
            }
        removed:
            // stash winner in the weights buffer temporarily (values before softmax)
            weights[(size_t)row * k + out_i] = bv;
            indices[(size_t)row * k + out_i] = bi;
        }
        // softmax over the k stashed values (descending order)
        float mx = weights[(size_t)row * k];
        for (int i = 1; i < k; i++) mx = fmaxf(mx, weights[(size_t)row * k + i]);
        float s = 0.0f;
        for (int i = 0; i < k; i++) {
            weights[(size_t)row * k + i] = __expf(weights[(size_t)row * k + i] - mx);
            s += weights[(size_t)row * k + i];
        }
        float inv = 1.0f / s;
        for (int i = 0; i < k; i++) weights[(size_t)row * k + i] *= inv;
    }
}

// logits, topk_weights, topk_indices are device pointers
extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E,
                      int k) {
    moe_gate_kernel<<<M, 256>>>(logits, topk_weights, topk_indices, M, E, k);
    cudaDeviceSynchronize();
}
