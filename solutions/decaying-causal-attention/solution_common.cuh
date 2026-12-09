// Arch-independent CUDA-core implementation (fallback tier): the fused
// register-blocked double GEMM and the two-kernel scalar path. The sm_121
// file adds the round-21 3xTF32 tensor path on top (D == 64) and
// delegates the remaining shapes to dca_cuda_core_solve below; sm_90 and
// sm_100 alias their whole solve() surface to dca_cuda_core_solve (no
// tensor-core carrier on those targets — the family's established split).
#include <cuda_runtime.h>
#include <math.h>

// Decaying Causal Attention (LeetGPU #92): output = (Q·K^T/sqrt(D) ⊙ mask)·V
// where mask[n,m] = gamma^(n-m) for m <= n else 0 — NO softmax, a plain
// masked score matrix times V. Q,K,V (N,D) fp32. tol 1e-3.
// Perf: N=4096, D=64.
//
// Design (perf shape N=4096, D=64): fused register-blocked double GEMM —
// block tile 64 rows x 64 keys; score tile lives in registers (4x4 per
// thread, k streamed in 16-float smem chunks); the causal decay mask is
// applied in-register (no score buffer, no exp/softmax); O accumulates in
// registers (thread owns one row x 4 D-slices). 1.70 ms vs 10.25 ms for
// the naive two-kernel version. Shapes with D > 64, D % 4 != 0, or
// seq_len % 64 != 0 fall back to the simple two-kernel path (scores to a
// global buffer, then PV).
__global__ void decay_scores_kernel(const float* Q, const float* K, float* S, int N, int D,
                                    float inv_scale, float gamma) {
    long long total = (long long)N * N;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
    int n = (int)(i / N);
    int m = (int)(i % N);
    const float* qrow = Q + (size_t)n * D;
    const float* krow = K + (size_t)m * D;
    float acc = 0.0f;
    for (int d = 0; d < D; d++) acc += qrow[d] * krow[d];
    if (m > n) {
        S[i] = 0.0f;
    } else {
        S[i] = acc * inv_scale * powf(gamma, (float)(n - m));
    }
    }
}

__global__ void pv_kernel(const float* S, const float* V, float* output, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (i >= total) return;
    int n = (int)(i / D);
    int d = (int)(i % D);
    const float* srow = S + (long long)n * N;
    float acc = 0.0f;
    for (int m = 0; m <= n; m++) acc += srow[m] * V[(size_t)m * D + d];
    output[i] = acc;
}


// Fused register-blocked double GEMM (the measured winner): block tile
// 64 rows x 64 keys, score tile in registers (4x4/thread, k-chunked smem
// staging), mask+decay applied in-register, O accumulated in registers
// (thread owns one row x 4 D-slices of 4). Requires D <= 64, D % 4 == 0.
#define RRF 64
#define CKF 64
#define KDF 16

__global__ void fused_rb_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                const float* __restrict__ V, float* __restrict__ output, int N,
                                int D, float inv_scale, float gamma) {
    extern __shared__ float dyn[];
    float* s_a = dyn;                 // RRF * KDF
    float* s_b = s_a + RRF * KDF;     // KDF * CKF
    float* s_v = s_b + KDF * CKF;     // CKF * D
    float* s_s = s_v + CKF * D;       // RRF * CKF

    int row_base = blockIdx.x * RRF;
    int tid = threadIdx.x;
    const int n_d4 = D / 4;

    // score phase mapping: 16x16 grid of 4x4 sub-tiles
    const int stx = tid / 16;
    const int sty = tid % 16;
    const int r0 = stx * 4;
    float sacc[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) sacc[u][v2] = 0.f;

    // O mapping: thread owns row orow, slice group osl (4 slices of 4)
    const int orow = tid / 4;
    const int osl = tid % 4;
    float oac[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) oac[u][v2] = 0.f;
    const int my_n = row_base + orow;

    for (int kt = 0; kt < N; kt += CKF) {
        // stage V tile
        for (int part = tid; part < CKF * n_d4; part += blockDim.x) {
            int kk = part / n_d4, d4 = part % n_d4;
            int m = kt + kk;
            float4 vv = (m < N) ? *((const float4*)(V + (size_t)m * D) + d4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            *((float4*)(s_v + kk * D) + d4) = vv;
        }
        // k-chunked scores
        for (int d0 = 0; d0 < D; d0 += KDF) {
            for (int part = tid; part < RRF * KDF; part += blockDim.x) {
                int r = part / KDF, dd = part % KDF;
                int n = row_base + r;
                s_a[r * KDF + dd] = (n < N && d0 + dd < D) ? Q[(size_t)n * D + d0 + dd] : 0.f;
            }
            for (int part = tid; part < KDF * CKF; part += blockDim.x) {
                int dd = part / CKF, kk = part % CKF;
                int m = kt + kk;
                s_b[dd * CKF + kk] = (m < N && d0 + dd < D) ? K[(size_t)m * D + d0 + dd] : 0.f;
            }
            __syncthreads();
            for (int dd = 0; dd < KDF; dd++) {
                float ar[4], br[4];
                for (int u = 0; u < 4; u++) ar[u] = s_a[(r0 + u) * KDF + dd];
                for (int v2 = 0; v2 < 4; v2++) br[v2] = s_b[dd * CKF + sty * 4 + v2];
                for (int u = 0; u < 4; u++)
                    for (int v2 = 0; v2 < 4; v2++) sacc[u][v2] += ar[u] * br[v2];
            }
            __syncthreads();
        }
        // mask + decay + stage S tile
        for (int u = 0; u < 4; u++)
            for (int v2 = 0; v2 < 4; v2++) {
                int n = row_base + r0 + u;
                int m = kt + sty * 4 + v2;
                float val = 0.f;
                if (n < N && m < N && m <= n)
                    val = sacc[u][v2] * inv_scale * powf(gamma, (float)(n - m));
                s_s[(r0 + u) * CKF + sty * 4 + v2] = val;
                sacc[u][v2] = 0.f;
            }
        __syncthreads();
        // O accumulate
        if (my_n < N) {
            for (int kk = 0; kk < CKF; kk++) {
                float s = s_s[orow * CKF + kk];
                for (int sl = 0; sl < 4; sl++) {
                    int d4 = osl * 4 + sl;
                    if (d4 >= n_d4) break;
                    float* a4 = oac[sl];
                    const float* vv = s_v + kk * D + d4 * 4;
                    a4[0] += s * vv[0];
                    a4[1] += s * vv[1];
                    a4[2] += s * vv[2];
                    a4[3] += s * vv[3];
                }
            }
        }
        __syncthreads();
    }
    if (my_n < N) {
        for (int sl = 0; sl < 4; sl++) {
            int d4 = osl * 4 + sl;
            if (d4 >= n_d4) break;
            float4 o = make_float4(oac[sl][0], oac[sl][1], oac[sl][2], oac[sl][3]);
            *((float4*)(output + (size_t)my_n * D) + d4) = o;
        }
    }
}

// CUDA-core fallback dispatcher, shared by the per-arch solve() stubs: the
// sm_121 file routes D == 64 to the round-21 tensor kernel and every other
// shape here; sm_90/sm_100 route EVERY shape here (their per-arch files
// define dca_sm121_solve as an alias of this function).
extern "C" void dca_cuda_core_solve(const float* Q, const float* K, const float* V,
                                    float* output, int seq_len, int d_model, float gamma) {
    float inv_scale = 1.0f / sqrtf((float)d_model);
    // Bulk + tail (T59), 2-D+ rule: the fused register-blocked kernel keeps
    // its vectorized bulk for EVERY seq_len — the launch is ceil-div so the
    // last (partial) block tile is an edge tile whose threads are already
    // guarded in-kernel (staging fills 0 past N, O stores masked on
    // my_n < N). The old `seq_len % 64 == 0` gate dropped ragged seq_len to
    // the two-kernel whole-problem-scalar path. d_model % 4 != 0 stays on
    // the fallback: the fused kernel's float4 O stores at row bases my_n*D
    // would fault (alignment, not laziness).
    if (d_model <= 64 && d_model % 4 == 0) {
        size_t smem = (size_t)(RRF + CKF) * KDF * 4 + (size_t)CKF * d_model * 4 +
                      (size_t)RRF * CKF * 4;
        cudaFuncSetAttribute(fused_rb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        fused_rb_kernel<<<(seq_len + RRF - 1) / RRF, 256, smem>>>(Q, K, V, output, seq_len,
                                                                  d_model, inv_scale, gamma);
    } else {
        size_t ns = (size_t)seq_len * seq_len;
        float* S;
        cudaMalloc(&S, ns * sizeof(float));
        {
            long long total = (long long)seq_len * seq_len;
            int blocks = (int)((total + 255) / 256);
            if (blocks > 65535) blocks = 65535;
            decay_scores_kernel<<<blocks, 256>>>(Q, K, S, seq_len, d_model, inv_scale, gamma);
        }
        {
            long long total = (long long)seq_len * d_model;
            int blocks = (int)((total + 255) / 256);
            pv_kernel<<<blocks, 256>>>(S, V, output, seq_len, d_model);
        }
        cudaDeviceSynchronize();
        cudaFree(S);
    }
    cudaDeviceSynchronize();
}

// Arch dispatch contract: each per-arch file defines solve(). sm_121
// implements the tensor path inline and delegates the rest to
// dca_cuda_core_solve; sm_90/sm_100 alias the whole surface to it.
