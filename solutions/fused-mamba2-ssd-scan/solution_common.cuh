// Fused Mamba-2 SSD scan (LeetGPU #154, hard): per (batch, head) sequence, a
// head_dim x state_dim state decays by a data-dependent scalar per token, takes a
// rank-1 update, and reads out y = (S·C + D*x) ⊙ silu(z). Perf shape batch=2,
// seq_len=4096, num_heads=32, head_dim=64, num_groups=4, state_dim=128 — 64
// independent (b,h) sequences of 4096 dependent steps.
//
// Design: one BLOCK per (b, h) sequence — 64 blocks run concurrently, each streaming
// its 4096-step recurrence with the state S (64x128 = 32 KB) in shared memory:
//   per step t: S *= exp(A*Delta_t);  S += Delta_t * x_t ⊗ B_g_t;  y_t = (S·C_g_t +
//   D*x_t) ⊙ silu(z_t), with Delta = softplus(dt + dt_bias) fused in.
// Three smem passes per step (decay, rank-1 update, readout) = ~24.5k element-ops
// over 256 threads ≈ 96/thread/step — the dependent chain is ~0.3-1 ms per block,
// and the 64 blocks overlap. The chunked-SSD quadratic form would restructure the
// chain into GEMMs, but the block-parallel sequential scan already hides the latency
// across the 64 independent sequences; correctness lands first here.
#include <cuda_runtime.h>
#include <math_constants.h>

#define M2_THREADS 256

__global__ void __launch_bounds__(M2_THREADS)
mamba2_scan_kernel(const float* __restrict__ x, const float* __restrict__ dt,
                   const float* __restrict__ dt_bias, const float* __restrict__ A,
                   const float* __restrict__ B, const float* __restrict__ C,
                   const float* __restrict__ D, const float* __restrict__ z,
                   float* __restrict__ y, int seq_len, int num_heads, int num_groups,
                   int head_dim, int state_dim, int heads_per_group) {
    int bh = blockIdx.x;
    int b = bh / num_heads;
    int h = bh - b * num_heads;
    int g = h / heads_per_group;
    float Ah = A[h];
    float dbias = dt_bias[h];
    float Dh = D[h];

    extern __shared__ float S[];     // head_dim * state_dim
    const int tid = threadIdx.x;
    const int total = head_dim * state_dim;
    for (int i = tid; i < total; i += M2_THREADS) S[i] = 0.0f;
    __syncthreads();

    // tensor layouts: x/z/y: ((b*seq + t)*num_heads + h)*head_dim + p; dt:
    // (b*seq + t)*num_heads + h; B/C: ((b*seq + t)*num_groups + g)*state_dim + s
    const float* xb = x + (size_t)b * seq_len * num_heads * head_dim;
    const float* zb = z + (size_t)b * seq_len * num_heads * head_dim;
    float* yb = y + (size_t)b * seq_len * num_heads * head_dim;
    const float* dtb = dt + (size_t)b * seq_len * num_heads;
    const float* Bb = B + (size_t)b * seq_len * num_groups * state_dim;
    const float* Cb = C + (size_t)b * seq_len * num_groups * state_dim;

    for (int t = 0; t < seq_len; t++) {
        float dtraw = dtb[(size_t)t * num_heads + h] + dbias;
        float delta = logf(1.0f + __expf(dtraw));       // softplus
        float decay = __expf(Ah * delta);
        const float* xt = xb + (size_t)t * num_heads * head_dim + h * head_dim;
        const float* zt = zb + (size_t)t * num_heads * head_dim + h * head_dim;
        float* yt = yb + (size_t)t * num_heads * head_dim + h * head_dim;
        const float* Bt = Bb + (size_t)t * num_groups * state_dim + g * state_dim;
        const float* Ct = Cb + (size_t)t * num_groups * state_dim + g * state_dim;
        // decay + rank-1 update in ONE pass (saves a barrier per step):
        // S[p][s] = S[p][s]*decay + delta * x[p] * B[s]
        for (int i = tid; i < total; i += M2_THREADS) {
            int p = i / state_dim, s = i - p * state_dim;
            S[i] = S[i] * decay + delta * xt[p] * Bt[s];
        }
        __syncthreads();
        // 3. readout: y[p] = (sum_s S[p][s]*C[s] + D*x[p]) * silu(z[p]) —
        // 4 lanes cooperate per row (each sums state_dim/4 elements), then a
        // 4-lane shuffle reduce keeps all 256 threads busy
        {
            int lanes = 4;
            int p = tid / lanes;
            int sl = tid - p * lanes;
            float acc = 0.0f;
            // dead threads (p >= head_dim) must still hit the full-mask shuffle
            if (p < head_dim) {
                const float* Srow = S + (size_t)p * state_dim;
                for (int s = sl; s < state_dim; s += lanes) acc += Srow[s] * Ct[s];
            }
            #pragma unroll
            for (int off = lanes / 2; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (p < head_dim && sl == 0) {
                float gate = zt[p] / (1.0f + __expf(-zt[p]));
                yt[p] = (acc + Dh * xt[p]) * gate;
            }
        }
        __syncthreads();
    }
}

// x, dt, dt_bias, A, B, C, D, z, y are device pointers
extern "C" void solve(const float* x, const float* dt, const float* dt_bias, const float* A,
                      const float* B, const float* C, const float* D, const float* z, float* y,
                      int batch, int seq_len, int num_heads, int head_dim, int num_groups,
                      int state_dim) {
    int heads_per_group = num_heads / num_groups;
    size_t smem = (size_t)head_dim * state_dim * 4;
    cudaFuncSetAttribute(mamba2_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    dim3 grid(batch * num_heads);
    mamba2_scan_kernel<<<grid, M2_THREADS, smem>>>(x, dt, dt_bias, A, B, C, D, z, y,
                                                   seq_len, num_heads, num_groups,
                                                   head_dim, state_dim, heads_per_group);
    cudaDeviceSynchronize();
}
