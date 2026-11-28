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

    // row max (two-stage: per-thread partial, then thread-0 fold)
    float mx = -INFINITY;
    for (int i = tid; i < C; i += blockDim.x) mx = fmaxf(mx, lg[i]);
    red[tid] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < blockDim.x; i++) m = fmaxf(m, red[i]);
        smx = m;
    }
    __syncthreads();

    // sum of exp shifted
    float s = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) s += __expf(lg[i] - smx);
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
