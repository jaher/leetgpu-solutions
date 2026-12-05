// TurboQuant KV-cache attention scores (LeetGPU #95, hard): scores (fp32)
// = Q · K̃^T where K̃_s = codebook[K_idx[s,:]]·Pi + (√(π/2)/D)·γ_s·(signs[s,:]·S_mat).
// Perf shape B=32, S=32768, D=128, C=16 (134M output FLOPs after decomposition).
//
// Design — algebraic regrouping so no key is ever materialized:
//   scores[b,s] = Σ_d cb[K_idx[s,d]]·(Q_b·Pi[:,d]) + scale·γ_s·Σ_d signs[s,d]·(Q_b·S_mat[:,d])
// Three kernels:
//   1. tq_precompute: QPi[b,d] = Σ_k Q[b,k]·Pi[k,d] and QS[b,d] = Σ_k Q[b,k]·S_mat[k,d]
//      (B×D each, one regblock-style pass over two D×D matrices — tiny: 32×128×128×2 = 1M FLOP)
//   2. tq_mse_kernel: per (b,s) dot of the dequantized row: Σ_d cb[K_idx[s,d]]·QPi[b,d]
//      — block per s-row, threads sweep d, block reduce; codebook in smem
//   3. tq_qjl_kernel: per (b,s): scale·γ_s·Σ_d signs[s,d]·QS[b,d] — same shape,
//      signs as int8 (±1), accumulate in fp32
// Kernels 2 and 3 fuse into one: same (b,s) grid, same reduction shape.
//
// Reference layout notes (from challenge.py): K_idx (S,D) uint8, qjl_signs (S,D)
// int8 ±1, gamma (S,), Pi/S_mat (D,D) row-major, codebook (C,). K̃_mse row =
// K_centroids[s,:] @ Pi (row-vector times matrix). scores (B,S) fp32.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

__global__ void tq_precompute(const float* __restrict__ Q, const float* __restrict__ Pi,
                              const float* __restrict__ S_mat, float* __restrict__ QPi,
                              float* __restrict__ QS, int B, int D) {
    // grid: (D/32, B); each block computes one (b, 32-dim) stripe of both products
    int b = blockIdx.y;
    int d0 = blockIdx.x * 32;
    int d = d0 + threadIdx.x;
    if (d >= D) return;
    float a1 = 0.f, a2 = 0.f;
    for (int k = 0; k < D; k++) {
        float q = Q[(size_t)b * D + k];
        a1 += q * Pi[(size_t)k * D + d];
        a2 += q * S_mat[(size_t)k * D + d];
    }
    QPi[(size_t)b * D + d] = a1;
    QS[(size_t)b * D + d] = a2;
}

// fused MSE + QJL. Block = 256 threads handling an s-chunk of 16 rows × all
// B ≤ 32 queries: thread tid owns (r0 = tid/32, b = tid%32) and does the full
// D-dot for TWO rows (r0 and r0+8) — 512 (s,b) pairs per block. The key side is
// PRE-DECODED during staging: s_kv[r][d] = codebook[K_idx[...]] and
// s_gsg[r][d] = (scale·γ_r)·sign[...] — both as fp32 — so the dot loop is two
// LDS + two FMA per element with no dependent codebook lookup, and QPi/QS rows
// (all B staged once) amortize over the 16-row chunk. Dynamic smem (D to 256,
// B to 32: up to ~148 KB fp32 side — see solve() for the opt-in); padded row
// strides kill the 32-way bank conflict of the unpadded layout.
#define TQ_CHUNK 16
__global__ void __launch_bounds__(256)
tq_score_kernel(const float* __restrict__ QPi, const float* __restrict__ QS,
                const uint8_t* __restrict__ K_idx, const int8_t* __restrict__ signs,
                const float* __restrict__ gamma, const float* __restrict__ codebook,
                float* __restrict__ scores, int B, int S, int D, float scale) {
    extern __shared__ float tq_smem[];
    // layout (fp32, float4-padded row strides): [B*DP QPi][B*DP QS][TQ*DP kv][TQ*DP g·sg].
    // DP = (D & ~3) + 4: 16B-aligned rows (DP%4==0), spread 4..20 banks apart (no
    // full 32-way conflicts), tail element unused.
    const int DP = (D & ~3) + 4;
    float* s_qp = tq_smem;
    float* s_qs = tq_smem + (size_t)B * DP;
    float* s_kv = s_qs + (size_t)B * DP;
    float* s_gsg = s_kv + (size_t)TQ_CHUNK * DP;
    const int tid = threadIdx.x;
    const int chunk = blockIdx.x * TQ_CHUNK;
    for (int idx = tid; idx < TQ_CHUNK * D; idx += 256) {
        int r = idx / D, d = idx % D;
        int gs = chunk + r;
        if (gs < S) {
            s_kv[r * DP + d] = codebook[K_idx[(size_t)gs * D + d]];
            s_gsg[r * DP + d] = scale * gamma[gs] * (float)signs[(size_t)gs * D + d];
        }
    }
    for (int idx = tid; idx < B * D; idx += 256) {
        int b = idx / D, d = idx % D;
        s_qp[b * DP + d] = QPi[idx];
        s_qs[b * DP + d] = QS[idx];
    }
    __syncthreads();
    const int r0 = tid >> 5;          // 0..7 — rows r0 and r0+8
    const int b = tid & 31;
    if (b >= B) return;
    const float4* qp4 = (const float4*)(s_qp + (size_t)b * DP);
    const float4* qs4 = (const float4*)(s_qs + (size_t)b * DP);
    const int D4 = D >> 2;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        const int r = r0 + half * 8;
        const int gs = chunk + r;
        if (gs >= S) break;
        const float4* kv4 = (const float4*)(s_kv + (size_t)r * DP);
        const float4* gsg4 = (const float4*)(s_gsg + (size_t)r * DP);
        float acc = 0.f;
        #pragma unroll 2
        for (int d4 = 0; d4 < D4; d4++) {
            float4 kv = kv4[d4], gsg = gsg4[d4], qp = qp4[d4], qs = qs4[d4];
            acc += kv.x * qp.x + gsg.x * qs.x;
            acc += kv.y * qp.y + gsg.y * qs.y;
            acc += kv.z * qp.z + gsg.z * qs.z;
            acc += kv.w * qp.w + gsg.w * qs.w;
        }
        for (int d = D4 << 2; d < D; d++)          // D%4 tail
            acc += s_kv[r * DP + d] * s_qp[b * DP + d] + s_gsg[r * DP + d] * s_qs[b * DP + d];
        scores[(size_t)b * S + gs] = acc;
    }
}

// Q, K_idx, qjl_signs, gamma, Pi, S_mat, codebook, scores are device pointers
extern "C" void solve(const float* Q, const unsigned char* K_idx, const signed char* qjl_signs,
                      const float* gamma, const float* Pi, const float* S_mat,
                      const float* codebook, float* scores, int B, int S, int D, int C) {
    (void)C;
    // quantized-Q scratch cached across calls (workspace-caching pattern;
    // at 0.278 ms total the two per-call cudaMalloc/Free pairs are a
    // measurable fraction)
    static float* d_qpi = nullptr;
    static float* d_qs = nullptr;
    static size_t cap = 0;
    size_t need = (size_t)B * D * 4;
    if (cap < need) {
        if (d_qpi) cudaFree(d_qpi);
        if (d_qs) cudaFree(d_qs);
        cudaMalloc(&d_qpi, need);
        cudaMalloc(&d_qs, need);
        cap = need;
    }
    dim3 pgrid((D + 31) / 32, B);
    tq_precompute<<<pgrid, 32>>>(Q, Pi, S_mat, d_qpi, d_qs, B, D);
    float scale = sqrtf((float)M_PI / 2.0f) / (float)D;
    int DP = (D & ~3) + 4;
    size_t smem = ((size_t)B * DP * 2 + (size_t)TQ_CHUNK * DP * 2) * 4;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(tq_score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             96 * 1024);
        attr_set = true;
    }
    tq_score_kernel<<<(S + TQ_CHUNK - 1) / TQ_CHUNK, 256, smem>>>(
        d_qpi, d_qs, K_idx, qjl_signs, gamma, codebook, scores, B, S, D, scale);
    cudaDeviceSynchronize();
}
