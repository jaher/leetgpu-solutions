// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// GAE Reverse Scan (LeetGPU #110): per batch row, deltas[t] = r[t] +
// gamma*v[t+1] − v[t] (v[S]=0); advantages[t] = deltas[t] + decay·
// advantages[t+1] with decay = gamma·lam — a reverse linear recurrence
// with zero initial carry. tol 1e-3. Perf: B=64, S=4096.
//
// Design (v2, chunk-parallel): block per batch row; the row splits into
// C = ceil(S/CS) chunks (CS = 256). Phase 1: each thread folds its chunk
// backward into a linear-map pair (A, B): carry_out = A·carry_in + B.
// Phase 2: thread 0 composes the C pairs sequentially (C ≤ 16 for the
// perf shape). Phase 3: threads re-walk their chunk applying the
// incoming carry and write advantages. The serial work per thread
// drops from S to S/C.
#define CS 256

// Clean implementation: separate kernels for clarity and correctness.
__global__ void gae_fold_kernel(const float* __restrict__ rewards,
                                const float* __restrict__ values, float* __restrict__ chunkA,
                                float* __restrict__ chunkB, float gamma, float decay, int S) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int nchunks = (S + CS - 1) / CS;
    if (c >= nchunks) return;
    const float* r = rewards + (size_t)b * S;
    const float* v = values + (size_t)b * S;
    int c0 = c * CS;
    int c1 = min(c0 + CS, S);
    float A = 1.0f, B = 0.0f;
    for (int i = c1 - 1; i >= c0; i--) {
        float nv = (i + 1 < S) ? v[i + 1] : 0.0f;
        float delta = r[i] + gamma * nv - v[i];
        B = delta + decay * B;
        A *= decay;
    }
    long long idx = (size_t)b * nchunks + c;
    chunkA[idx] = A;
    chunkB[idx] = B;
}

// Composes carries RIGHT-TO-LEFT: the carry entering chunk c is the
// advantage value just past its right edge, adv[c1] = B[c+1] +
// A[c+1]*adv[c1+CS] (the first output of chunk c+1 as a function of ITS
// incoming carry). X[n-1] = 0 (nothing past the sequence end).
__global__ void gae_carry_kernel(const float* __restrict__ chunkA, const float* __restrict__ chunkB,
                                 float* __restrict__ carries, int S) {
    int b = blockIdx.x;
    int nchunks = (S + CS - 1) / CS;
    const float* A = chunkA + (size_t)b * nchunks;
    const float* B = chunkB + (size_t)b * nchunks;
    float* X = carries + (size_t)b * nchunks;
    float carry = 0.0f;
    for (int c = nchunks - 1; c >= 0; c--) {
        X[c] = carry;
        carry = B[c] + A[c] * carry;
    }
}

__global__ void gae_apply_kernel(const float* __restrict__ rewards,
                                 const float* __restrict__ values,
                                 const float* __restrict__ carries, float* __restrict__ advantages,
                                 float gamma, float decay, int S) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int nchunks = (S + CS - 1) / CS;
    if (c >= nchunks) return;
    const float* r = rewards + (size_t)b * S;
    const float* v = values + (size_t)b * S;
    float* adv = advantages + (size_t)b * S;
    int c0 = c * CS;
    int c1 = min(c0 + CS, S);
    float carry = carries[(size_t)b * nchunks + c];
    // walk forward through the chunk? No: the recurrence runs BACKWARD
    // over t; the carry entering chunk [c0,c1) is advantages[c1] (the
    // value one past the chunk's end). Walking backward within the chunk:
    for (int i = c1 - 1; i >= c0; i--) {
        float nv = (i + 1 < S) ? v[i + 1] : 0.0f;
        float delta = r[i] + gamma * nv - v[i];
        carry = delta + decay * carry;
        adv[i] = carry;
    }
}

// rewards, values, advantages are device pointers
extern "C" void solve(const float* rewards, const float* values, float* advantages, float gamma,
                      float lam, int B, int S) {
    int nchunks = (S + CS - 1) / CS;
    float decay = gamma * lam;
    // chunk scratch cached across calls (workspace-caching pattern; at
    // 0.072 ms total the three per-call cudaMalloc/Free pairs are a
    // measurable fraction)
    static float* scratch = nullptr;   // [dA | dB | dX] packed
    static size_t cap = 0;
    size_t need = 3 * (size_t)B * nchunks * sizeof(float);
    if (cap < need) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    float* dA = scratch;
    float* dB = scratch + (size_t)B * nchunks;
    float* dX = dB + (size_t)B * nchunks;
    gae_fold_kernel<<<B, nchunks>>>(rewards, values, dA, dB, gamma, decay, S);
    gae_carry_kernel<<<B, 1>>>(dA, dB, dX, S);
    gae_apply_kernel<<<B, nchunks>>>(rewards, values, dX, advantages, gamma, decay, S);
    cudaDeviceSynchronize();
}
