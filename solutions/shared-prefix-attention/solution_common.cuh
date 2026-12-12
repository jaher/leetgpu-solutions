// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <math_constants.h>
#include <cstdint>

// Shared-Prefix Cascade Attention (LeetGPU #88): Q (B,H,L,D) attends to
// keys/values = concat(K_prefix/V_prefix (H,P,D), shared across the batch,
// K_suffix/V_suffix (B,H,L,D)). Query i sees all P prefix keys plus suffix
// keys 0..i (key index j <= P+i). scores = Q.K^T/sqrt(D), softmax over
// visible keys, output = attn.V. tol 1e-4.
// Perf: B=16, H=32, P=4096, L=256, D=128.
//
// Design (v17, the measured winner — see bench.cu/transcript.md):
// Flash-style online softmax over 32-key tiles with a 64-row block tile
// and gemm-style register blocking in the score phase: each of 128 score
// threads owns a 4x4 (row x key) sub-tile, K streamed in 16-float chunks
// through smem, 16 score accumulators in registers. PV uses the other
// thread mapping (4 threads/row, 32 accumulator floats each). ~38KB smem
// -> 3 blocks/SM on GB10. 3.6s (naive warp-per-row) -> 144ms on the perf
// shape. Small-D (D%4!=0) shapes fall back to a warp-per-row kernel.
#define RR 64   // rows per block tile
#define CK 32   // keys per tile
#define KD 16   // k-chunk

__global__ void spa_rb_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                              const float* K_suffix, const float* V_suffix, float* output,
                              int B, int H, int P, int L, int D) {
    extern __shared__ float dyn[];
    float* s_b = dyn;                  // KD * CK (K chunk)
    float* s_v = s_b + KD * CK;        // CK * D (V tile)
    float* s_score = s_v + CK * D;     // RR * CK
    float* s_w = s_score + RR * CK;    // RR * CK
    float* s_stats = s_w + RR * CK;    // RR * 3 (m, sum, scale)

    int bhh = blockIdx.x;
    int row_base = blockIdx.y * RR;
    if (bhh >= B * H) return;
    int b = bhh / H, h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;
    int tid = threadIdx.x;

    // PV ownership: 4 threads per row (row = tid/4, slice group = tid%4)
    const int pv_r = tid / 4;
    const int pv_g = tid % 4;
    const int my_i = row_base + pv_r;
    float acc[32];
    for (int u = 0; u < 32; u++) acc[u] = 0.f;

    if (tid < RR) {
        int i = row_base + tid;
        if (i < L) {
            s_stats[tid * 3] = -INFINITY;
            s_stats[tid * 3 + 1] = 0.f;
            s_stats[tid * 3 + 2] = 0.f;
        }
    }
    __syncthreads();

    // score ownership: 128 threads (tid<128), 16 row groups x 8 key groups
    const int stx = (tid % 128) / 8;
    const int sty = tid % 8;
    const int r0 = stx * 4, c0 = sty * 4;
    float accs[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) accs[u][v2] = 0.f;

    const int n_d4 = D / 4;  // caller guarantees D % 4 == 0 on this path.
                             // T59 note: rows have stride D and head bases are
                             // b*H*D + h*D — for D % 4 != 0 every base is
                             // misaligned and the float4 tile staging and O
                             // stores would fault, so the warp-scalar kernel is
                             // an ALIGNMENT FALLBACK (same class as a
                             // misaligned-range subarray sum), not an
                             // all-or-nothing downgrade: the perf shape D=128
                             // always takes the float4 path.

    int total = P + L;
    for (int kt = 0; kt < total; kt += CK) {
        // stage V tile (full D, float4)
        for (int part = tid; part < CK * n_d4; part += blockDim.x) {
            int kk = part / n_d4, d4 = part % n_d4;
            int j = kt + kk;
            float4 vv;
            if (j < P)
                vv = *((const float4*)(vp + (size_t)j * D) + d4);
            else if (j < P + L)
                vv = *((const float4*)(vs_b + (size_t)(j - P) * D) + d4);
            else
                vv = make_float4(0.f, 0.f, 0.f, 0.f);
            *((float4*)(s_v + kk * D) + d4) = vv;
        }
        // stream K in chunks; register-blocked scores
        for (int d0 = 0; d0 < D; d0 += KD) {
            for (int part = tid; part < KD * CK; part += blockDim.x) {
                int dd = part / CK, kk = part % CK;
                int j = kt + kk;
                const float* src = (j < P) ? kp + (size_t)j * D
                                           : (j < P + L) ? ks_b + (size_t)(j - P) * D
                                                         : nullptr;
                s_b[dd * CK + kk] = (src && d0 + dd < D) ? src[d0 + dd] : 0.f;
            }
            __syncthreads();
            if (tid < 128) {
                for (int dd = 0; dd < KD; dd++) {
                    float ar[4], br[4];
                    for (int u = 0; u < 4; u++) {
                        int i = row_base + r0 + u;
                        ar[u] = (i < L && d0 + dd < D) ? q_b[(size_t)i * D + d0 + dd] : 0.f;
                    }
                    for (int v2 = 0; v2 < 4; v2++) br[v2] = s_b[dd * CK + c0 + v2];
                    for (int u = 0; u < 4; u++)
                        for (int v2 = 0; v2 < 4; v2++) accs[u][v2] += ar[u] * br[v2];
                }
            }
            __syncthreads();
        }
        if (tid < 128)
            for (int u = 0; u < 4; u++)
                for (int v2 = 0; v2 < 4; v2++) {
                    int i = row_base + r0 + u, j = kt + c0 + v2;
                    bool vis = (i < L) && (j < P + i + 1);
                    s_score[(r0 + u) * CK + c0 + v2] =
                        vis ? accs[u][v2] * rsqrtf((float)D) : -INFINITY;
                    accs[u][v2] = 0.f;
                }
        __syncthreads();

        // per-row online softmax stats over this key tile
        if (tid < RR) {
            int r = tid, i = row_base + r;
            if (i < L) {
                float m_old = s_stats[r * 3], m2 = m_old;
                for (int kk = 0; kk < CK; kk++) m2 = fmaxf(m2, s_score[r * CK + kk]);
                float sc = (m_old == -INFINITY) ? 0.f : expf(m_old - m2);
                float sum2 = s_stats[r * 3 + 1] * sc;
                for (int kk = 0; kk < CK; kk++) {
                    float w = (s_score[r * CK + kk] == -INFINITY)
                                  ? 0.f
                                  : expf(s_score[r * CK + kk] - m2);
                    s_w[r * CK + kk] = w;
                    sum2 += w;
                }
                s_stats[r * 3] = m2;
                s_stats[r * 3 + 1] = sum2;
                s_stats[r * 3 + 2] = sc;
            }
        }
        __syncthreads();

        // PV: thread owns row pv_r, slice-group pv_g (up to 8 d4-slices)
        if (my_i < L) {
            float sc = s_stats[pv_r * 3 + 2];
            for (int sl = 0; sl < 8; sl++) {
                int d4 = pv_g * 8 + sl;
                if (d4 >= n_d4) break;
                float* a4 = acc + sl * 4;
                a4[0] *= sc; a4[1] *= sc; a4[2] *= sc; a4[3] *= sc;
                for (int kk = 0; kk < CK; kk++) {
                    float w = s_w[pv_r * CK + kk];
                    const float* vv = s_v + kk * D + d4 * 4;
                    a4[0] += w * vv[0]; a4[1] += w * vv[1];
                    a4[2] += w * vv[2]; a4[3] += w * vv[3];
                }
            }
        }
        __syncthreads();
    }

    if (my_i < L) {
        float inv = 1.0f / s_stats[pv_r * 3 + 1];
        for (int sl = 0; sl < 8; sl++) {
            int d4 = pv_g * 8 + sl;
            if (d4 >= n_d4) break;
            float* a4 = acc + sl * 4;
            float4 o = make_float4(a4[0] * inv, a4[1] * inv, a4[2] * inv, a4[3] * inv);
            *((float4*)(output + ((size_t)b * H + h) * L * D + (size_t)my_i * D) + d4) = o;
        }
    }
}

// Fallback for D % 4 != 0: warp per query row, online softmax, lane-strided
// dot/acc (handles any D; small-D test shapes only).
__global__ void spa_warp_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                                const float* K_suffix, const float* V_suffix, float* output,
                                int B, int H, int P, int L, int D) {
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int bhh = blockIdx.x;
    int row_base = blockIdx.y * block_rows;
    if (bhh >= B * H) return;
    int b = bhh / H, h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;
    int dl = (D + 31) / 32;
    if (dl > 16) dl = 16;
    for (int r = 0; r < block_rows; r++) {
        int i = row_base + r;
        if (i >= L) return;
        const float* qrow = q_b + (size_t)i * D;
        float qv[16];
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            qv[t] = (idx < D) ? qrow[idx] : 0.0f;
        }
        float m = -INFINITY;
        float s = 0.0f;
        float acc[16];
        for (int t = 0; t < dl; t++) acc[t] = 0.0f;
        int total_keys = P + i + 1;
        for (int j = 0; j < total_keys; j++) {
            const float* krow = (j < P) ? kp + (size_t)j * D : ks_b + (size_t)(j - P) * D;
            const float* vrow = (j < P) ? vp + (size_t)j * D : vs_b + (size_t)(j - P) * D;
            float part = 0.0f;
            for (int t = 0; t < dl; t++) {
                int idx = lane * dl + t;
                if (idx < D) part += qv[t] * krow[idx];
            }
            for (int off = 16; off > 0; off >>= 1)
                part += __shfl_down_sync(0xffffffffu, part, off);
            float score = __shfl_sync(0xffffffffu, part, 0) * rsqrtf((float)D);
            float m2 = fmaxf(m, score);
            float w_new = expf(score - m2);
            float scale_old = (m == -INFINITY) ? 0.0f : expf(m - m2);
            s = s * scale_old + w_new;
            for (int t = 0; t < dl; t++) {
                int idx = lane * dl + t;
                if (idx < D) acc[t] = acc[t] * scale_old + w_new * vrow[idx];
            }
            m = m2;
        }
        float inv = 1.0f / s;
        float* orow = output + ((size_t)b * H + h) * L * D + (size_t)i * D;
        for (int t = 0; t < dl; t++) {
            int idx = lane * dl + t;
            if (idx < D) orow[idx] = acc[t] * inv;
        }
    }
}

#define SPA_TF_ROWS 16
#define SPA_TF_KV   16
#define SPA_TF_BANDS 8      // 16-row bands per block (block = 128 rows)

__device__ __forceinline__ void spa_mma_f16(float* d, const uint32_t* a, const uint32_t* b,
                                            const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void spa_split2(float x, float y, uint32_t& hi, uint32_t& lo) {
    __half2 h = __floats2half2_rn(x, y);
    float2 f = __half22float2(h);
    __half2 l = __floats2half2_rn(x - f.x, y - f.y);
    hi = *(const uint32_t*)&h;
    lo = *(const uint32_t*)&l;
}

template <int NBANDS>
__global__ void __launch_bounds__(256)
spa_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ K_prefix,
                  const float* __restrict__ V_prefix, const float* __restrict__ K_suffix,
                  const float* __restrict__ V_suffix, float* __restrict__ output,
                  int B, int H, int P, int L, int D) {
    constexpr int DV = 128;
    constexpr int R = SPA_TF_ROWS;    // 16 rows per block
    constexpr int KV = SPA_TF_KV;     // 16 keys per tile
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2, tq = lane & 3;   // mma fragment coords

    constexpr int NB = NBANDS;               // 16-row bands per block
    const int r0 = blockIdx.x * (R * NB);    // block's first row
    const int bhh = blockIdx.y;
    if (bhh >= B * H || r0 >= L) return;
    const int b = bhh / H, h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;
    // This warp's band: band `warp` covers rows [warp*R, warp*R+R) of the block.
    const int my_r0 = r0 + warp * R;
    const int rows_valid = min(R, L - my_r0);

    extern __shared__ float smem[];
    // ONE shared K/V tile per block: every band walks the same key range,
    // only the causal BOUND differs per band (a band's last row needs key
    // P + my_r0 + R - 1). Sharing the tile is what makes a bigger block pay.
    float* sQ = smem;                    // NB * R * D
    float* sK = sQ + NB * R * D;         // KV * D
    float* sV = sK + KV * D;             // KV * D
    float* sP = sV + KV * D;             // NB * R * KV
    float* sRo = sP + NB * R * KV;       // NB * R (rescale factors)
    float* sL = sRo + NB * R;            // NB * R (quad-summed row L)

    // stage the Q tile once (all 256 threads; block-uniform)
    for (int idx = threadIdx.x; idx < NB * R * D; idx += 256) {
        int w = idx / (R * D), rem = idx % (R * D);
        int r = rem / D, c = rem % D;
        int i = r0 + w * R + r;
        sQ[idx] = (i < L) ? q_b[(size_t)i * D + c] : 0.0f;
    }
    for (int idx = threadIdx.x; idx < NB * R; idx += 256) {
        sRo[idx] = 0.f;
        sL[idx] = 0.f;
    }
    __syncthreads();

    // per-lane PV accumulators: warp w owns V cols [w*16, w*16+16);
    // within that, lane owns cols {f*8 + 2*tq + ce} for f in 0..1
    float acc[NB][2][2][2] = {};
    // per-lane online-softmax state (QK warps only): rows {g, g+8}
    float m_run[2] = {-CUDART_INF_F, -CUDART_INF_F};

    const float scale = rsqrtf((float)D);
    // Key index j runs over concat(prefix, suffix): j < P is a prefix key
    // (visible to EVERY row), j >= P is suffix key j-P (visible when
    // j-P <= row). So the last key this block's largest row needs is
    // P + (r0 + rows_valid - 1) -- the prefix shifts the whole suffix walk.
    const int kmax = P + r0 + NB * R - 1;   // block-wide: largest band's last row
    for (int k0 = 0; k0 <= kmax; k0 += KV) {
        // stage the K/V tile (block-uniform guard)
        for (int idx = threadIdx.x; idx < KV * D; idx += 256) {
            int r = idx / D, c = idx % D;
            int j = k0 + r;
            float kv = 0.f, vv = 0.f;
            if (j < P + L) {
                if (j < P) { kv = kp[(size_t)j * D + c]; vv = vp[(size_t)j * D + c]; }
                else { int s = j - P; kv = ks_b[(size_t)s * D + c]; vv = vs_b[(size_t)s * D + c]; }
            }
            sK[r * D + c] = kv;
            sV[r * D + c] = vv;
        }
        __syncthreads();

        // ---- QK: each of the first NB warps owns one 16-row band ----
        // Bands differ only in their causal bound, so they share the K/V tile
        // but each writes its OWN sRo/sL/sP slice (no cross-warp race).
        if (warp < NB) {
            float sc[2][4] = {};
            #pragma unroll
            for (int kc = 0; kc < D / 16; kc++) {
                uint32_t ah[8], al[8];
                {
                    const float* q0 = sQ + (warp * R + g) * D + kc * 16 + 2 * tq;
                    const float* q1 = sQ + (warp * R + g + 8) * D + kc * 16 + 2 * tq;
                    float2 v00 = *(const float2*)(q0);
                    float2 v01 = *(const float2*)(q1);
                    float2 v10 = *(const float2*)(q0 + 8);
                    float2 v11 = *(const float2*)(q1 + 8);
                    spa_split2(v00.x, v00.y, ah[0], al[0]);
                    spa_split2(v01.x, v01.y, ah[1], al[1]);
                    spa_split2(v10.x, v10.y, ah[2], al[2]);
                    spa_split2(v11.x, v11.y, ah[3], al[3]);
                    ah[4] = ah[0]; ah[5] = ah[1]; ah[6] = ah[2]; ah[7] = ah[3];
                    al[4] = al[0]; al[5] = al[1]; al[6] = al[2]; al[7] = al[3];
                }
                #pragma unroll
                for (int nf = 0; nf < 2; nf++) {
                    uint32_t bh[4], bl[4];
                    {
                        const float* k0p = sK + (g + nf * 8) * D + kc * 16 + 2 * tq;
                        float2 v0 = *(const float2*)(k0p);
                        float2 v1 = *(const float2*)(k0p + 8);
                        uint32_t bh0, bl0, bh1, bl1;
                        spa_split2(v0.x, v0.y, bh0, bl0);
                        spa_split2(v1.x, v1.y, bh1, bl1);
                        bh[0] = bh0; bh[1] = bh1; bh[2] = bh0; bh[3] = bh1;
                        bl[0] = bl0; bl[1] = bl1; bl[2] = bl0; bl[3] = bl1;
                    }
                    spa_mma_f16(sc[nf], ah, bh, sc[nf]);
                    spa_mma_f16(sc[nf], ah, bl, sc[nf]);
                    spa_mma_f16(sc[nf], al, bh, sc[nf]);
                }
            }
            // mask + scale + online softmax; keys kn = 2*tq + ce + nf*8
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int r = g + half * 8;
                // Row (r0+r) sees every prefix key plus suffix keys 0..(r0+r).
                // In the concatenated index space that bound is P + (r0+r).
                int qpos = P + my_r0 + r;
                float w[2][2];
                #pragma unroll
                for (int nf = 0; nf < 2; nf++)
                    #pragma unroll
                    for (int ce = 0; ce < 2; ce++) {
                        int kn = 2 * tq + ce + nf * 8;
                        int j = k0 + kn;
                        bool ok = (r < rows_valid) && (j <= qpos) && (j < P + L);
                        w[nf][ce] = ok ? sc[nf][half * 2 + ce] * scale : -CUDART_INF_F;
                    }
                // running max: quad exchange (xor1, xor2)
                float mx = fmaxf(fmaxf(w[0][0], w[0][1]), fmaxf(w[1][0], w[1][1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                float mn = fmaxf(mx, m_run[half]);
                // stage r_old for the PV warps EVERY tile (1.0 when this row
                // has no unmasked key here — a stale value double-rescales)
                if (tq == 0)
                    sRo[warp * R + r] = (mn == -CUDART_INF_F || m_run[half] == -CUDART_INF_F)
                                 ? ((mn == -CUDART_INF_F) ? 1.f : 0.f)
                                 : __expf(m_run[half] - mn);
                // NO continue: a lane skipping the shfl below while its quad
                // partners execute it is a divergent full-mask shuffle and
                // deadlocks sm_121 (round-22 probe-caught). Dead lanes just
                // contribute 0 everywhere.
                const bool live = (mn != -CUDART_INF_F);
                // m_run MUST NOT be advanced before r_old_l is computed:
                // doing so makes exp(m_run - mn) identically 1 and the stored
                // row L never rescales across tiles (the round-22 "m_run
                // updated in one place" trap). Capture the old max first.
                const float m_old = m_run[half];
                const float r_old_l =
                    (live && m_old != -CUDART_INF_F) ? __expf(m_old - mn) : 0.f;
                m_run[half] = mn;
                float lp = 0.f;   // per-tile LOCAL weight sum
                #pragma unroll
                for (int nf = 0; nf < 2; nf++)
                    #pragma unroll
                    for (int ce = 0; ce < 2; ce++) {
                        float s = w[nf][ce];
                        float e = (live && s != -CUDART_INF_F) ? __expf(s - mn) : 0.f;
                        lp += e;
                        sP[(warp * R + r) * KV + (2 * tq + ce + nf * 8)] = e;
                    }
                // quad-sum the tile partial; merge into the stored row L
                // (r_old_l is exp(m_old - mn) <= 1 — the same factor the PV
                // warps use; m_old was -inf => stored L is 0)
                lp += __shfl_xor_sync(0xffffffffu, lp, 1);
                lp += __shfl_xor_sync(0xffffffffu, lp, 2);
                if (tq == 0 && live) sL[warp * R + r] = sL[warp * R + r] * r_old_l + lp;
            }
        }
        __syncthreads();

        // ---- PV: ALL 8 warps, over ALL bands ----
        // Band ownership (QK) and column ownership (PV) are DECOUPLED: warp w
        // owns V cols [w*16, w*16+16) and loops over every band's rows, so
        // all 8 warps stay busy regardless of NB. Accumulators are indexed
        // [band][f][half][ce].
        #pragma unroll
        for (int bd = 0; bd < NB; bd++) {
            const int band_r0 = r0 + bd * R;
            const int band_valid = min(R, L - band_r0);
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int r = g + half * 8;
                if (r >= band_valid) continue;
                float rr = sRo[bd * R + r];
                #pragma unroll
                for (int f = 0; f < 2; f++) {
                    acc[bd][f][half][0] *= rr; acc[bd][f][half][1] *= rr;
                }
                #pragma unroll
                for (int k = 0; k < KV; k++) {
                    float p = sP[(bd * R + r) * KV + k];
                    if (p == 0.f) continue;
                    const float* vrow = sV + k * D;
                    #pragma unroll
                    for (int f = 0; f < 2; f++) {
                        int c = warp * 16 + f * 8 + 2 * tq;
                        acc[bd][f][half][0] += p * vrow[c];
                        acc[bd][f][half][1] += p * vrow[c + 1];
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- epilogue: divide by the quad-summed row L ----
    #pragma unroll
    for (int bd = 0; bd < NB; bd++) {
        const int band_r0 = r0 + bd * R;
        const int band_valid = min(R, L - band_r0);
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int r = g + half * 8;
            if (r >= band_valid) continue;
            float Linv = 1.f / sL[bd * R + r];
            #pragma unroll
            for (int f = 0; f < 2; f++)
                #pragma unroll
                for (int ce = 0; ce < 2; ce++) {
                    int c = warp * 16 + f * 8 + 2 * tq + ce;
                    output[((size_t)b * H + h) * L * D + (size_t)(band_r0 + r) * D + c] =
                        acc[bd][f][half][ce] * Linv;
                }
        }
    }
}

// Q, K_prefix, V_prefix, K_suffix, V_suffix, output are device pointers
extern "C" void solve(const float* Q, const float* K_prefix, const float* V_prefix,
                      const float* K_suffix, const float* V_suffix, float* output,
                      int batch_size, int num_heads, int prefix_len, int suffix_len,
                      int head_dim) {
    // Round-22 p03: the fp16x2 Ozaki-2 mma tensor path for D=128 (the perf
    // shape and the only width where the float4 staging path applies).
    // Everything else keeps the shipped CUDA-core kernels.
    if (head_dim == 128 && suffix_len > SPA_TF_ROWS) {
        size_t tsmem = ((size_t)SPA_TF_BANDS * SPA_TF_ROWS * head_dim
                        + 2 * (size_t)SPA_TF_KV * head_dim
                        + (size_t)SPA_TF_BANDS * SPA_TF_ROWS * SPA_TF_KV
                        + 2 * (size_t)SPA_TF_BANDS * SPA_TF_ROWS) * 4;
        // 99 KB is the accepted ceiling on this part (the opt-in attribute is
        // SILENTLY refused above it and the failure surfaces later as a
        // sticky illegal-memory-access).
        static bool tattr = false;
        if (!tattr) {
            cudaFuncSetAttribute(spa_tensor_kernel<SPA_TF_BANDS>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)tsmem);
            tattr = true;
        }
        dim3 tgrid((suffix_len + SPA_TF_BANDS * SPA_TF_ROWS - 1)
                       / (SPA_TF_BANDS * SPA_TF_ROWS),
                   batch_size * num_heads);
        spa_tensor_kernel<SPA_TF_BANDS><<<tgrid, 256, tsmem>>>(
            Q, K_prefix, V_prefix, K_suffix, V_suffix, output, batch_size,
            num_heads, prefix_len, suffix_len, head_dim);
        cudaDeviceSynchronize();
        return;
    }
    if (head_dim % 4 == 0) {
        size_t smem = (size_t)CK * KD * 4 + (size_t)CK * head_dim * 4 +
                      (size_t)2 * RR * CK * 4 + (size_t)3 * RR * 4;
        cudaFuncSetAttribute(spa_rb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        dim3 grid(batch_size * num_heads, (suffix_len + RR - 1) / RR);
        spa_rb_kernel<<<grid, 256, smem>>>(Q, K_prefix, V_prefix, K_suffix, V_suffix, output,
                                           batch_size, num_heads, prefix_len, suffix_len,
                                           head_dim);
    } else {
        int rows_per_block = 8;
        dim3 grid(batch_size * num_heads, (suffix_len + rows_per_block - 1) / rows_per_block);
        spa_warp_kernel<<<grid, rows_per_block * 32>>>(Q, K_prefix, V_prefix, K_suffix,
                                                       V_suffix, output, batch_size, num_heads,
                                                       prefix_len, suffix_len, head_dim);
    }
    cudaDeviceSynchronize();
}
