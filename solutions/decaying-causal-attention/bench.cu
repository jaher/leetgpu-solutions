// Perf: Decaying Causal Attention — upstream perf shape N=4096, D=64,
// gamma=0.9. Two GEMM-shaped passes (~4.3 GFLOP) + a 67MB score buffer.
// Variants:
//   v1: two kernels — scores one-thread-per-(n,m), PV one-thread-per-(n,d)
//   v2: fused per-row-block: block per 32-row tile, scores in smem chunks,
//       PV accumulated in registers (no score buffer, single kernel)
//   v3: v1 with float4 in the PV kernel (D=64 → 16 float4 slices)
//   v4: fully fused register-blocked double GEMM — score tile in registers
//       (4x4/thread, k-chunked staging), mask+decay in-register, O in
//       registers (shipped)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__global__ void ds_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                          float* __restrict__ S, int N, int D, float inv_scale, float gamma) {
    long long total = (long long)N * N;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int n = (int)(i / N);
        int m = (int)(i % N);
        const float* qrow = Q + (size_t)n * D;
        const float* krow = K + (size_t)m * D;
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc += qrow[d] * krow[d];
        S[i] = (m > n) ? 0.0f : acc * inv_scale * powf(gamma, (float)(n - m));
    }
}

__global__ void bench_pv_kernel(const float* __restrict__ S, const float* __restrict__ V,
                          float* __restrict__ output, int N, int D) {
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

// v3: PV with float4 over d
__global__ void pv_f4_kernel(const float* __restrict__ S, const float* __restrict__ V,
                             float* __restrict__ output, int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * (D / 4);
    if (i >= total) return;
    int n = (int)(i / (D / 4));
    int d4 = (int)(i % (D / 4));
    const float* srow = S + (long long)n * N;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4* V4 = (const float4*)V;
    for (int m = 0; m <= n; m++) {
        float s = srow[m];
        float4 vv = V4[(size_t)m * (D / 4) + d4];
        acc.x += s * vv.x;
        acc.y += s * vv.y;
        acc.z += s * vv.z;
        acc.w += s * vv.w;
    }
    float4* o4 = (float4*)output;
    o4[(size_t)n * (D / 4) + d4] = acc;
}

// v2: fused — block per 32-row tile; key chunks of 32 staged in smem;
// score tile computed per chunk, PV accumulated in registers
#define RR2 32
#define CK2 32
__global__ void fused_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                             const float* __restrict__ V, float* __restrict__ output, int N, int D,
                             float inv_scale, float gamma) {
    __shared__ float s_s[RR2][CK2];
    __shared__ float s_v[CK2][64];  // D <= 64 supported
    int row_base = blockIdx.x * RR2;
    int tid = threadIdx.x;
    int n_d = D < 64 ? D : 64;

    // register accumulators: thread owns (row = tid/8, d4 = tid%8)
    int my_r = tid / 8;      // 0..3 (4 rows per thread with 32-row tile? no:
    // 256 threads / 32 rows = 8 threads per row; each owns D/8 = 8 floats
    // for D=64. Redo: my_r = tid/8 in 0..31, slice = tid%8 → 8 floats of D
    int sl0 = (tid % 8) * (n_d / 8);
    float acc[8];
    for (int u = 0; u < 8; u++) acc[u] = 0.f;
    int my_n = row_base + my_r;

    for (int kt = 0; kt <= my_n; kt += CK2) {
        // stage V chunk
        for (int part = tid; part < CK2 * (n_d / 4); part += blockDim.x) {
            int kk = part / (n_d / 4), d4 = part % (n_d / 4);
            int m = kt + kk;
            float4 vv = (m < N) ? *((const float4*)(V + (size_t)m * D) + d4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            *((float4*)&s_v[kk][d4 * 4]) = vv;
        }
        // scores for rows row_base..row_base+31, keys kt..kt+31
        for (int part = tid; part < RR2 * CK2; part += blockDim.x) {
            int r = part / CK2, kk = part % CK2;
            int n = row_base + r;
            int m = kt + kk;
            float s = 0.f;
            if (n < N && m <= n) {
                const float* qrow = Q + (size_t)n * D;
                const float* krow = K + (size_t)m * D;
                for (int d = 0; d < D; d++) s += qrow[d] * krow[d];
                s = s * inv_scale * powf(gamma, (float)(n - m));
            }
            s_s[r][kk] = s;
        }
        __syncthreads();
        // PV accumulate: rows my_r, slices sl0..sl0+7
        if (my_n < N) {
            for (int kk = 0; kk < CK2; kk++) {
                float s = s_s[my_r][kk];
                for (int u = 0; u < 8; u++) {
                    int d = sl0 + u;
                    if (d < n_d) acc[u] += s * s_v[kk][d];
                }
            }
        }
        __syncthreads();
    }
    if (my_n < N) {
        for (int u = 0; u < 8; u++) {
            int d = sl0 + u;
            if (d < n_d) output[(size_t)my_n * D + d] = acc[u];
        }
    }
}

// v4: fully fused register-blocked double GEMM (the shipped design):
// score tile in registers (4x4/thread, k-chunked staging), mask+decay
// in-register, O accumulated in registers. Replaces the separate score
// buffer entirely.
#define RRF 64
#define CKF 64
#define KDF 16

__global__ void bench_fused_rb_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                const float* __restrict__ V, float* __restrict__ output, int N,
                                int D, float inv_scale, float gamma) {
    extern __shared__ float dyn[];
    float* s_a = dyn;
    float* s_b = s_a + RRF * KDF;
    float* s_v = s_b + KDF * CKF;
    float* s_s = s_v + CKF * D;
    int row_base = blockIdx.x * RRF;
    int tid = threadIdx.x;
    const int n_d4 = D / 4;
    const int stx = tid / 16;
    const int sty = tid % 16;
    const int r0 = stx * 4;
    float sacc[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) sacc[u][v2] = 0.f;
    const int orow = tid / 4;
    const int osl = tid % 4;
    float oac[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) oac[u][v2] = 0.f;
    const int my_n = row_base + orow;
    for (int kt = 0; kt < N; kt += CKF) {
        for (int part = tid; part < CKF * n_d4; part += blockDim.x) {
            int kk = part / n_d4, d4 = part % n_d4;
            int m = kt + kk;
            float4 vv = (m < N) ? *((const float4*)(V + (size_t)m * D) + d4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
            *((float4*)(s_v + kk * D) + d4) = vv;
        }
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


// v5 (round-21): bench-local copy of the shipped 3xTF32 tensor kernel
// (renamed bench_* to avoid the link clash with the solution TU — the
// transcript's v4 lesson). Includes and helpers duplicated deliberately.
#include <math_constants.h>

#define DCA21_QROWS 64
#define DCA21_KTILE 64
#define DCA21_D 64

__device__ __forceinline__ float bench_dca21_to_tf32(float x) {
    float r;
    asm("{\n  .reg .b32 t;\n   cvt.rna.tf32.f32 t, %1;\n   mov.b32 %0, t;\n}"
        : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void bench_dca21_mma_tf32(float* d, const float* a, const float* b,
                                              const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]),
          "f"(b[0]), "f"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
__device__ __forceinline__ float bench_dca21_ex2(float x) {
    float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}

// FOLD: template on whether the rank-1 decay factors fold into the mma
// operands (gamma >= 0.75). The non-fold path applies gamma^(n-m) per
// score cell in the epilogue (ex2 of a nonpositive exponent — exact
// underflow behavior identical to the reference's pow).
template <int FOLD>
__global__ void __launch_bounds__(512)
bench_dca21_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                    const float* __restrict__ V, float* __restrict__ out,
                    int N, float scale, float gamma, float log2gamma) {
    extern __shared__ float smem[];
    float* sQ  = smem;                          // [64][64] query rows
    float* sKV = sQ + DCA21_QROWS * DCA21_D;    // [64][64] K tile, then V^T
    float* sSc = sKV + DCA21_KTILE * DCA21_D;   // [64][64] decayed scores

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * DCA21_QROWS;
    const int wt = warp >> 2;                   // 16-row A tile 0..3
    const int kr = warp & 3;                    // key/dim role 0..3

    // ---- stage Q rows (zeros out of range)
    for (int idx = tid; idx < DCA21_QROWS * DCA21_D; idx += 512) {
        int r = idx / DCA21_D, c = idx % DCA21_D;
        int gi = row0 + r;
        float v = 0.f;
        if (gi < N) v = Q[(size_t)gi * DCA21_D + c];
        sQ[r * DCA21_D + c] = v;
    }
    // FOLD: per-lane-constant B factors for this lane's K-fragment rows
    // (keys kr*16+g and kr*16+8+g — nh=0/1 of the QK phase).
    float bf0 = 0.f, bf1 = 0.f;
    if (FOLD) {
        bf0 = bench_dca21_ex2((float)(63 - (kr * 16 + g)) * log2gamma);
        bf1 = bench_dca21_ex2((float)(63 - (kr * 16 + 8 + g)) * log2gamma);
    }
    __syncthreads();

    // PV register accumulators (6-call split: main + 5 corrections): warp
    // (wt, kr) covers rows [wt*16, +16) x dims [kr*16, +16). All 64 keys
    // of each k-tile accumulate HERE, in one warp's registers.
    float pvc[6][2][4];
    #pragma unroll
    for (int c = 0; c < 6; c++)
        #pragma unroll
        for (int f = 0; f < 2; f++)
            #pragma unroll
            for (int e = 0; e < 4; e++) pvc[c][f][e] = 0.f;

    // CAUSAL walk: the block's causal key union = [0, m_hi] (block-wide
    // bound — per-warp bounds leave smem rows unstaged, the family
    // lesson). Tiles fully past the diagonal are never visited.
    const int m_hi = min(N - 1, row0 + DCA21_QROWS - 1);
    for (int k0 = 0; k0 <= m_hi; k0 += DCA21_KTILE) {
        const int tn = min(DCA21_KTILE, m_hi - k0 + 1);
        // ---- stage K tile (rows = keys; zeros past the causal bound)
        for (int idx = tid; idx < DCA21_KTILE * DCA21_D; idx += 512) {
            int r = idx / DCA21_D, c = idx % DCA21_D;
            int pos = k0 + r;
            float v = 0.f;
            if (r < tn) v = K[(size_t)pos * DCA21_D + c];
            sKV[r * DCA21_D + c] = v;
        }
        __syncthreads();

        // ---- QK phase: warp (wt, kr) covers rows [wt*16, +16) x keys
        // [kr*16, +16) — 2 n-windows of 8 keys each, 8 k-steps of 8 dims.
        // A reg r -> (row = g + 8*(r&1), k = t + 4*(r>>1)); B row = key.
        // FOLD: A[row] = gamma^(row0+row-k0-63) multiplies the A fragment
        // (2 ex2 per lane per tile, hoisted out of the k-walk); B[key]
        // is the per-lane-constant bf pair. The mma then produces
        // already-decayed raw scores; the epilogue applies only the
        // causal mask + scale.
        {
            float af0 = 0.f, af1 = 0.f;
            if (FOLD) {
                af0 = bench_dca21_ex2((float)(row0 + wt * 16 + g - k0 - 63) * log2gamma);
                af1 = bench_dca21_ex2((float)(row0 + wt * 16 + g + 8 - k0 - 63) * log2gamma);
            }
            float cq[6][2][4];
            #pragma unroll
            for (int c = 0; c < 6; c++)
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) cq[c][nh][e] = 0.f;
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4], b_raw[2][2];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    a_raw[r] = sQ[(wt * 16 + g + 8 * (r & 1)) * DCA21_D +
                                  ks * 8 + t + 4 * (r >> 1)];
                    if (FOLD) a_raw[r] *= (r & 1) ? af1 : af0;
                }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    b_raw[nh][0] = sKV[(kr * 16 + nh * 8 + g) * DCA21_D + ks * 8 + t];
                    b_raw[nh][1] = sKV[(kr * 16 + nh * 8 + g) * DCA21_D + ks * 8 + t + 4];
                    if (FOLD) {
                        b_raw[nh][0] *= (nh ? bf1 : bf0);
                        b_raw[nh][1] *= (nh ? bf1 : bf0);
                    }
                }
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = bench_dca21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = bench_dca21_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                float bh[2][2], bl[2][2], blh[2][2], bll[2][2];
                #pragma unroll
                for (int nh = 0; nh < 2; nh++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[nh][e] = bench_dca21_to_tf32(b_raw[nh][e]);
                        bl[nh][e] = b_raw[nh][e] - bh[nh][e];
                        blh[nh][e] = bench_dca21_to_tf32(bl[nh][e]);
                        bll[nh][e] = bl[nh][e] - blh[nh][e];
                    }
                #pragma unroll
                for (int nh = 0; nh < 2; nh++) {
                    bench_dca21_mma_tf32(cq[0][nh], ah, bh[nh], cq[0][nh]);
                    bench_dca21_mma_tf32(cq[1][nh], ah, bl[nh], cq[1][nh]);
                    bench_dca21_mma_tf32(cq[2][nh], al, bh[nh], cq[2][nh]);
                    bench_dca21_mma_tf32(cq[3][nh], alh, blh[nh], cq[3][nh]);
                    bench_dca21_mma_tf32(cq[4][nh], alh, bll[nh], cq[4][nh]);
                    bench_dca21_mma_tf32(cq[5][nh], all_, blh[nh], cq[5][nh]);
                }
            }
            // epilogue: causal mask (pos <= gi, else 0) + scale. The
            // non-fold path applies the per-cell decay here instead.
            #pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int row = wt * 16 + g + 8 * (e >> 1);
                    int kcol = kr * 16 + nh * 8 + 2 * t + (e & 1);
                    int gi = row0 + row;
                    int pos = k0 + kcol;
                    float v = 0.f;
                    if (pos <= gi && gi < N) {
                        v = (cq[0][nh][e] + cq[1][nh][e] + cq[2][nh][e] +
                             cq[3][nh][e] + cq[4][nh][e] + cq[5][nh][e]) * scale;
                        if (!FOLD)
                            v *= bench_dca21_ex2((float)(gi - pos) * log2gamma);
                    }
                    sSc[row * DCA21_KTILE + kcol] = v;
                }
            }
        }
        __syncthreads();

        // ---- stage V^T into the shared K/V buffer ([dim][krow])
        {
            for (int idx = tid; idx < DCA21_KTILE * DCA21_D; idx += 512) {
                int r = idx / DCA21_D, c = idx % DCA21_D;   // r = key row, c = dim
                int pos = k0 + r;
                float v = 0.f;
                if (r < tn) v = V[(size_t)pos * DCA21_D + c];
                sKV[c * DCA21_KTILE + r] = v;
            }
        }
        __syncthreads();
        {
            // PV: A = decayed scores (rows [wt*16,+16) x ALL 64 keys),
            // B = V^T (dims [kr*16,+16) x 64 keys). 8 k-steps of 8 keys.
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                float a_raw[4];
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    a_raw[r] = sSc[(wt * 16 + g + 8 * (r & 1)) * DCA21_KTILE +
                                   ks * 8 + t + 4 * (r >> 1)];
                float ah[4], al[4], alh[4], all_[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    ah[e] = bench_dca21_to_tf32(a_raw[e]); al[e] = a_raw[e] - ah[e];
                    alh[e] = bench_dca21_to_tf32(al[e]); all_[e] = al[e] - alh[e];
                }
                #pragma unroll
                for (int df = 0; df < 2; df++) {
                    int dim = kr * 16 + df * 8 + g;
                    float b_raw[2];
                    b_raw[0] = sKV[dim * DCA21_KTILE + ks * 8 + t];
                    b_raw[1] = sKV[dim * DCA21_KTILE + ks * 8 + t + 4];
                    float bh[2], bl[2], blh[2], bll[2];
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        bh[e] = bench_dca21_to_tf32(b_raw[e]); bl[e] = b_raw[e] - bh[e];
                        blh[e] = bench_dca21_to_tf32(bl[e]); bll[e] = bl[e] - blh[e];
                    }
                    bench_dca21_mma_tf32(pvc[0][df], ah, bh, pvc[0][df]);
                    bench_dca21_mma_tf32(pvc[1][df], ah, bl, pvc[1][df]);
                    bench_dca21_mma_tf32(pvc[2][df], al, bh, pvc[2][df]);
                    bench_dca21_mma_tf32(pvc[3][df], alh, blh, pvc[3][df]);
                    bench_dca21_mma_tf32(pvc[4][df], alh, bll, pvc[4][df]);
                    bench_dca21_mma_tf32(pvc[5][df], all_, blh, pvc[5][df]);
                }
            }
        }
        __syncthreads();
    }

    // ---- merge the 6 split accumulators, store O. Lane (g,t) reg e
    // holds cell (row = wt*16 + g + 8*(e>>1), dim = kr*16 + df*8 + 2t + (e&1)).
    #pragma unroll
    for (int df = 0; df < 2; df++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int row = wt * 16 + g + 8 * (e >> 1);
            int dim = kr * 16 + df * 8 + 2 * t + (e & 1);
            int gi = row0 + row;
            if (gi < N) {
                float acc = pvc[0][df][e] + pvc[1][df][e] + pvc[2][df][e] +
                            pvc[3][df][e] + pvc[4][df][e] + pvc[5][df][e];
                out[(size_t)gi * DCA21_D + dim] = acc;
            }
        }
    }
}

// smem (floats): sQ 64*64 + sKV 64*64 + sSc 64*64 = 12288 floats =
// 49,152 B. Attribute set PER CALL (the MLA probe lesson).
void bench_dca21_bench_launch(const float* Q, const float* K, const float* V,
                               float* out, int N, float gamma) {
    const size_t smem_bytes = (size_t)(DCA21_QROWS * DCA21_D +
                                      DCA21_KTILE * DCA21_D +
                                      DCA21_QROWS * DCA21_KTILE) * 4;
    float scale = 1.0f / sqrtf((float)DCA21_D);
    float log2gamma = log2f(gamma);
    dim3 grid((N + DCA21_QROWS - 1) / DCA21_QROWS);
    if (gamma >= 0.75f) {
        cudaFuncSetAttribute(bench_dca21_tensor_kernel<1>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        bench_dca21_tensor_kernel<1><<<grid, 512, smem_bytes>>>(Q, K, V, out, N, scale,
                                                          gamma, log2gamma);
    } else {
        cudaFuncSetAttribute(bench_dca21_tensor_kernel<0>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem_bytes);
        bench_dca21_tensor_kernel<0><<<grid, 512, smem_bytes>>>(Q, K, V, out, N, scale,
                                                          gamma, log2gamma);
    }
}


int main() {
    const int N = 4096, D = 64;
    float gamma = 0.9f;
    size_t n = (size_t)N * D;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *dQ, *dK, *dV, *dO, *dS;
    cudaMalloc(&dQ, n * 4);
    cudaMalloc(&dK, n * 4);
    cudaMalloc(&dV, n * 4);
    cudaMalloc(&dO, n * 4);
    cudaMalloc(&dS, (size_t)N * N * 4);
    cudaMemcpy(dQ, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), n * 4, cudaMemcpyHostToDevice);
    float inv_scale = 1.0f / sqrtf((float)D);
    cudaEvent_t a, b2;
    cudaEventCreate(&a);
    cudaEventCreate(&b2);
    const int iters = 20;
    auto time = [&](const char* name, auto&& launch) {
        for (int w = 0; w < 3; w++) launch(w);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; it++) launch(it);
        cudaEventRecord(b2);
        cudaDeviceSynchronize();
        float ms;
        cudaEventElapsedTime(&ms, a, b2);
        printf("%-46s %.4f ms\n", name, ms / iters);
    };
    auto v1 = [&](int) {
        ds_kernel<<<65535, 256>>>(dQ, dK, dS, N, D, inv_scale, gamma);
        bench_pv_kernel<<<(int)((n + 255) / 256), 256>>>(dS, dV, dO, N, D);
    };
    time("v1 two-kernel", v1);
    time("v3 two-kernel + float4 PV", [&](int) {
        ds_kernel<<<65535, 256>>>(dQ, dK, dS, N, D, inv_scale, gamma);
        pv_f4_kernel<<<(int)(((long long)N * D / 4 + 255) / 256), 256>>>(dS, dV, dO, N, D);
    });
    time("v2 fused per-row-block", [&](int) {
        fused_kernel<<<(N + RR2 - 1) / RR2, 256>>>(dQ, dK, dV, dO, N, D, inv_scale, gamma);
    });
    
    {
        size_t smem = (size_t)(RRF + CKF) * KDF * 4 + (size_t)CKF * D * 4 +
                      (size_t)RRF * CKF * 4;
        cudaFuncSetAttribute(bench_fused_rb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        time("v4 fused regblock 64x64", [&](int) {
            bench_fused_rb_kernel<<<N / RRF, 256, smem>>>(dQ, dK, dV, dO, N, D, inv_scale, gamma);
        });
    }
    {
        // v5 (round-21, shipped): 6-call 3xTF32 mma.sync m16n8k8 tensor
        // kernel with the rank-1 decay fold — the same kernel the shipped
        // solution_sm121.cu runs at this shape (extracted copy).
        time("v5 3xTF32 mma tensor + decay fold (shipped)", [&](int) {
            bench_dca21_bench_launch(dQ, dK, dV, dO, N, gamma);
        });
    }
// cross-check
    {
        std::vector<float> o1(n), o2(n);
        v1(0);
        cudaDeviceSynchronize();
        cudaMemcpy(o1.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        fused_kernel<<<(N + RR2 - 1) / RR2, 256>>>(dQ, dK, dV, dO, N, D, inv_scale, gamma);
        cudaDeviceSynchronize();
        cudaMemcpy(o2.data(), dO, n * 4, cudaMemcpyDeviceToHost);
        float maxd = 0;
        for (size_t j = 0; j < n; j++) maxd = fmaxf(maxd, fabsf(o1[j] - o2[j]));
        printf("v1 vs v2 max diff: %g\n", maxd);
    }
    return 0;
}
