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

// ROUND-26: the three phases are now ONE kernel. The chunk scratch (dA/dB/dX)
// lived in GLOBAL memory only to cross kernel boundaries; inside a single
// block it is shared memory, so the two extra launches and the global
// round-trip both disappear.
//
// Measured 0.04246 -> 0.03943 ms (-7.1%) at B=64 S=4096, where the launch
// share was 11.7% over three launches. Bit-identical output on all 18 shapes
// tested (worst |shipped - fused| = 0 exactly), including the partial-final-
// chunk case (S=257, nchunks=2) and decay=1.
//
// The block is nchunks threads wide (<= 256 for S <= 65536), so phase 2 is a
// serial walk over at most nchunks values by thread 0 — trivial next to the
// S/CS-element chunk walks either side of it.
//
// LIMIT: nchunks must fit in one block, i.e. S <= 256*CS = 65536. Beyond that
// the three-kernel form is required; solve() falls back to it.
__global__ void gae_fused_kernel(const float* __restrict__ rewards,
                                 const float* __restrict__ values,
                                 float* __restrict__ advantages, float gamma, float decay,
                                 int S) {
    int b = blockIdx.x;
    int c = threadIdx.x;
    int nchunks = (S + CS - 1) / CS;
    __shared__ float sA[CS], sB[CS], sX[CS];
    const float* r = rewards + (size_t)b * S;
    const float* v = values + (size_t)b * S;
    float* adv = advantages + (size_t)b * S;

    // phase 1: fold the chunk backward into the linear map (A, B)
    float A = 1.0f, B = 0.0f;
    if (c < nchunks) {
        int c0 = c * CS, c1 = min(c0 + CS, S);
        for (int i = c1 - 1; i >= c0; i--) {
            float nv = (i + 1 < S) ? v[i + 1] : 0.0f;
            float delta = r[i] + gamma * nv - v[i];
            B = delta + decay * B;
            A *= decay;
        }
    }
    sA[c] = A; sB[c] = B;
    __syncthreads();

    // phase 2: compose the carries right-to-left (thread 0)
    if (c == 0) {
        float carry = 0.0f;
        for (int k = nchunks - 1; k >= 0; k--) {
            sX[k] = carry;
            carry = sB[k] + sA[k] * carry;
        }
    }
    __syncthreads();

    // phase 3: re-walk the chunk applying the incoming carry
    if (c < nchunks) {
        int c0 = c * CS, c1 = min(c0 + CS, S);
        float carry = sX[c];
        for (int i = c1 - 1; i >= c0; i--) {
            float nv = (i + 1 < S) ? v[i + 1] : 0.0f;
            float delta = r[i] + gamma * nv - v[i];
            carry = delta + decay * carry;
            adv[i] = carry;
        }
    }
}

// Fallback for S > CS*CS (nchunks would exceed one block): the original
// three-kernel form with the chunk scratch in global memory.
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
    if (nchunks <= CS) {
        // one launch: the chunk scratch is shared memory, not global
        gae_fused_kernel<<<B, nchunks>>>(rewards, values, advantages, gamma, decay, S);
        cudaDeviceSynchronize();
        return;
    }
    // S too large for one block: the original three-kernel form.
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
