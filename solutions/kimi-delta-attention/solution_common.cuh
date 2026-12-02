// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Kimi Delta Attention (LeetGPU #120): per batch, state S (d, d),
// per step t:
//   S[i][j] *= a_t[i]                       (channel-wise decay)
//   kS[j] = sum_i k_t[i] * S[i][j]
//   S[i][j] += b_t * k_t[i] * (v_t[j] - kS[j])
//   o_t[j] = sum_i q_t[i] * S[i][j]
// Q/K/V/alpha (B,T,d), beta (B,T). tol 1e-3.
// Perf: B=4, T=8192, d=128.
//
// Design: block per batch; S staged in shared memory with PADDED rows
// (d+1 floats per row to avoid bank conflicts on column walks). 512
// threads: the d-thread column walks overlap with the flat d² elementwise
// update (66 ms vs 93 ms at 256 on the perf shape). The recurrence over
// t is serial — the parallel axes are the batch (blocks) and d (threads).
#define TPB 512

__global__ void kimi_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                            const float* __restrict__ V, const float* __restrict__ alpha,
                            const float* __restrict__ beta, float* __restrict__ output, int T,
                            int d) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int dp = d + 1;  // padded row stride
    float* S = smem; // d * dp
    float* kS = smem + (size_t)d * dp;    // d
    float* s_k = kS + d;                   // d
    float* s_v = s_k + d;                  // d
    float* s_q = s_v + d;                  // d
    float* s_a = s_q + d;                  // d

    // init S = 0
    for (long long i = tid; i < (long long)d * d; i += nt) S[(i / d) * dp + (i % d)] = 0.0f;
    __syncthreads();

    for (int t = 0; t < T; t++) {
        const float* kt = K + ((size_t)b * T + t) * d;
        const float* vt = V + ((size_t)b * T + t) * d;
        const float* at = alpha + ((size_t)b * T + t) * d;
        const float* qt = Q + ((size_t)b * T + t) * d;
        float bt = beta[(size_t)b * T + t];
        // stage vectors
        // M02: float4 staging when d%4==0 (perf shape d=128) — one 16B load
        // per four elements; the state-update loops keep scalar smem access.
        if ((d & 3) == 0) {
            const float4* k4 = (const float4*)kt;
            const float4* v4 = (const float4*)vt;
            const float4* q4 = (const float4*)qt;
            const float4* a4 = (const float4*)at;
            const int d4 = d >> 2;
            for (int i = tid; i < d4; i += nt) {
                float4 vk = k4[i], vv = v4[i], vq = q4[i], va = a4[i];
                *(float4*)&s_k[i * 4] = vk;
                *(float4*)&s_v[i * 4] = vv;
                *(float4*)&s_q[i * 4] = vq;
                *(float4*)&s_a[i * 4] = va;
            }
        } else {
        for (int i = tid; i < d; i += nt) {
            s_k[i] = kt[i];
            s_v[i] = vt[i];
            s_q[i] = qt[i];
            s_a[i] = at[i];
        }
        }
        __syncthreads();
        // 1. decay: row i scaled by a[i]
        for (int i = tid; i < d; i += nt) {
            float a = s_a[i];
            float* row = S + (size_t)i * dp;
            for (int j = 0; j < d; j++) row[j] *= a;
        }
        __syncthreads();
        // 2. kS[j] = sum_i k[i] * S[i][j]
        for (int j = tid; j < d; j += nt) {
            float acc = 0.0f;
            for (int i = 0; i < d; i++) acc += s_k[i] * S[(size_t)i * dp + j];
            kS[j] = acc;
        }
        __syncthreads();
        // 3. delta update: S[i][j] += b * k[i] * (v[j] - kS[j])
        long long total = (long long)d * d;
        for (long long i = tid; i < total; i += nt) {
            int r = (int)(i / d);
            int c = (int)(i % d);
            S[r * dp + c] += bt * s_k[r] * (s_v[c] - kS[c]);
        }
        __syncthreads();
        // 4. output: o[j] = sum_i q[i] * S[i][j]
        float* o = output + ((size_t)b * T + t) * d;
        for (int j = tid; j < d; j += nt) {
            float acc = 0.0f;
            for (int i = 0; i < d; i++) acc += s_q[i] * S[(size_t)i * dp + j];
            o[j] = acc;
        }
        __syncthreads();
    }
}

// Q, K, V, alpha, beta, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, const float* alpha,
                      const float* beta, float* output, int batch, int seq_len, int d) {
    size_t smem = (size_t)d * (d + 1) * sizeof(float) + 5 * (size_t)d * sizeof(float);
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(kimi_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    kimi_kernel<<<batch, TPB, smem>>>(Q, K, V, alpha, beta, output, seq_len, d);
    cudaDeviceSynchronize();
}
