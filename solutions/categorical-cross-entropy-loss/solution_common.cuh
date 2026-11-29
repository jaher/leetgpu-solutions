// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Categorical cross-entropy loss (LeetGPU #25):
//   loss = (1/N) * sum_i [ logsumexp(logits[i,:]) - logits[i, true_label[i]] ]
// computed with max-subtraction for stability, matching the reference.
//
// Design (winner of the variant bench, transcript.md): one block per row
// (256 threads). Two shared-memory reductions per row (max, then sum-exp),
// thread 0 applies log-sum-exp and atomicAdds the row loss. 196 GB/s vs
// warp-per-row 170 and thread-per-row 57 at the perf shape (N=10000, C=1000).
__global__ void cce_rows_kernel(const float* logits, const int* labels, float* loss, int N,
                                int C) {
    __shared__ float red[256];
    __shared__ float smx;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= N) return;

    const float* lg = logits + (size_t)row * C;
    const bool f4 = ((C & 3) == 0);   // row bases 16B-aligned when C%4==0

    // row max (two-stage: per-thread partial, then thread-0 fold); float4 path
    float mx = -INFINITY;
    if (f4) {
        int c4 = C >> 2;
        const float4* lg4 = (const float4*)lg;
        for (int i = tid; i < c4; i += blockDim.x) {
            float4 v = lg4[i];
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = tid; i < C; i += blockDim.x) mx = fmaxf(mx, lg[i]);
    }
    red[tid] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < blockDim.x; i++) m = fmaxf(m, red[i]);
        smx = m;
    }
    __syncthreads();

    // sum of exp shifted (float4 path when C%4==0)
    float s = 0.0f;
    if (f4) {
        int c4 = C >> 2;
        const float4* lg4 = (const float4*)lg;
        for (int i = tid; i < c4; i += blockDim.x) {
            float4 v = lg4[i];
            s += __expf(v.x - smx) + __expf(v.y - smx) + __expf(v.z - smx) + __expf(v.w - smx);
        }
    } else {
        for (int i = tid; i < C; i += blockDim.x) s += __expf(lg[i] - smx);
    }
    red[tid] = s;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; i++) sum += red[i];
        float log_sum_exp = smx + logf(sum);
        atomicAdd(loss, log_sum_exp - lg[labels[row]]);
    }
}

__global__ void finalize_loss_kernel(float* loss, float inv_n) { loss[0] *= inv_n; }

// logits, true_labels, loss are device pointers. Platform zeroes loss[0].
extern "C" void solve(const float* logits, const int* true_labels, float* loss, int N, int C) {
    cce_rows_kernel<<<N, 256>>>(logits, true_labels, loss, N, C);
    finalize_loss_kernel<<<1, 1>>>(loss, 1.0f / N);
    cudaDeviceSynchronize();
}
