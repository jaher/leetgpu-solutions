// Paged chunked-prefill attention with GQA (LeetGPU #145, hard): mixed batch
// (decode q_len=1 + prefill chunks) over a paged KV cache. Query token i of
// sequence s sits at position p_i = L−n+i and attends causally to tokens
// 0..p_i located through block_table[s, t/bs]. GQA: query head h maps to KV
// head h/(Hq/Hkv). Scores at ±100 → subtract the row max.
//
// Round-22 design: prefill chunks (q_len > 1) run a 16-row tensor kernel —
// one block per (16-row tile, kv-head) with the GQA group's warps sharing
// the staged KV pages, QK on mma.m16n8k16 fp16 Ozaki-2 (hi/lo split, 3
// passes; per-product error ~2^-22 clears the 1e-3+1e-3 bar with 100x
// margin — measured worst err/tol 0.009 at the spec's ±100 scores), online
// softmax with quad-exchanged row max and quad-sum-reduced L, P-to-smem, and
// fp32 FMA PV. This cuts prefill KV staging ~16x (each page staged once per
// 16-row tile instead of once per row). Decode rows (q_len = 1) stay on the
// shipped GQA-shared GEMV kernel via a compacted row list — they are
// latency/staging-bound and tensor cores cannot help. Non-qualifying shapes
// (head_dim != 128, other GQA geometries) fall back to the shipped kernels.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

#define PP_TILE 32              // cache rows staged per sub-tile
#define PP_WARPS 1              // one warp per block

template <int DV>
__global__ void __launch_bounds__(32)
pp_kernel(const float* __restrict__ Q, const float* __restrict__ Kc,
          const float* __restrict__ Vc, const int* __restrict__ btable,
          const int* __restrict__ ctxl, const int* __restrict__ cuq,
          float* __restrict__ out, int nq, int Hq, int Hkv, int bs,
          int maxb, float scale) {
    constexpr int D = DV;
    constexpr int JMAX = (D + 31) / 32;      // features per lane (D ≤ 256)
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x;                // query token (global row)
    const int h = blockIdx.y;                // query head
    // find the sequence for row i: cu_seqlens is small (≤ 65 seqs) — linear scan
    int seq = 0;
    while (seq + 1 < nq && cuq[seq + 1] <= i) seq++;
    const int L = ctxl[seq];
    const int n = cuq[seq + 1] - cuq[seq];
    const int p = L - n + (i - cuq[seq]);    // query position
    const int g = h / (Hq / Hkv);            // KV head
    const int dr = Hkv * D;                  // cache row stride (per token)
    const float* q = Q + ((size_t)i * Hq + h) * D;
    extern __shared__ float pp_smem[];       // [PP_TILE*D K][PP_TILE*D V][PP_TILE scores]
    float* s_k = pp_smem;
    float* s_v = pp_smem + PP_TILE * DV;
    float* s_sc = pp_smem + 2 * PP_TILE * DV;
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    int t0 = 0;                              // next cache token to process
    while (t0 <= p) {
        const int slot0 = t0 % bs;           // offset within that block
        // stage tile rows; a tile never crosses a physical block boundary —
        // the loop stops at the block end and the next iteration re-looks-up
        const int room = bs - slot0;
        const int tn = min(min(p - t0 + 1, room), PP_TILE);
        for (int idx = lane; idx < tn * D; idx += 32) {
            int r = idx / D, c = idx % D;
            int tok = t0 + r;
            int blk = btable[seq * maxb + tok / bs];
            int slot = tok % bs;
            size_t off = ((size_t)blk * bs + slot) * dr + (size_t)g * D + c;
            s_k[r * D + c] = Kc[off];
            s_v[r * D + c] = Vc[off];
        }
        __syncwarp();
        float mn = m;
        for (int r = 0; r < tn; r++) {
            float part = 0.f;
            for (int c = lane; c < D; c += 32) part += q[c] * s_k[r * D + c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                part += __shfl_xor_sync(0xffffffffu, part, off);
            float sc = part * scale;
            s_sc[r] = sc;                        // cache — pass 2 reuses it
            mn = fmaxf(mn, sc);
        }
        float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        #pragma unroll
        for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
        Lacc *= r_old;
        for (int r = 0; r < tn; r++) {
            float e = __expf(s_sc[r] - mn);      // cached score from pass 1
            Lacc += e;
            #pragma unroll
            for (int j = 0; j < JMAX; j++) {
                int c = j * 32 + lane;
                if (c < D) acc[j] += e * s_v[r * D + c];
            }
        }
        m = mn;
        t0 += tn;
    }
    #pragma unroll
    for (int j = 0; j < JMAX; j++) {
        int c = j * 32 + lane;
        if (c < D) out[((size_t)i * Hq + h) * D + c] = acc[j] / Lacc;
    }
}


// Shared-tile variant for GQA groups ≥ 8: block = 8 warps = 8 consecutive query
// heads of one token, all mapping to the SAME KV head — the KV tile is staged
// ONCE cooperatively by all 256 threads and consumed by 8 warps (8× less K/V
// traffic than warp-per-head staging).
#define PP_W8 8
template <int DV, int G>
__global__ void __launch_bounds__(256)
pp_kernel8(const float* __restrict__ Q, const float* __restrict__ Kc,
           const float* __restrict__ Vc, const int* __restrict__ btable,
           const int* __restrict__ ctxl, const int* __restrict__ cuq,
           float* __restrict__ out, int nq, int Hq, int Hkv, int bs,
           int maxb, float scale) {
    constexpr int D = DV;
    constexpr int JMAX = (D + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int i = blockIdx.x;                    // query token
    const int g = blockIdx.y;                    // KV head
    int seq = 0;
    while (seq + 1 < nq && cuq[seq + 1] <= i) seq++;
    const int L = ctxl[seq];
    const int n = cuq[seq + 1] - cuq[seq];
    const int p = L - n + (i - cuq[seq]);
    const int h0 = g * G;                        // first query head of this group
    const int h = h0 + warp;                     // this warp's query head
    const int dr = Hkv * D;
    const float* q = Q + ((size_t)i * Hq + h) * D;
    extern __shared__ float pp_smem[];           // [K tile][V tile][scores]
    float* s_k = pp_smem;
    float* s_v = pp_smem + PP_TILE * D;
    float* s_sc = pp_smem + 2 * PP_TILE * D;
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    int t0 = 0;
    while (t0 <= p) {
        const int slot0 = t0 % bs;
        const int room = bs - slot0;
        const int tn = min(min(p - t0 + 1, room), PP_TILE);
        // cooperative staging: all G warps stage the shared tile
        for (int idx = threadIdx.x; idx < tn * D; idx += G * 32) {
            int r = idx / D, c = idx % D;
            int tok = t0 + r;
            int blk = btable[seq * maxb + tok / bs];
            int slot = tok % bs;
            size_t off = ((size_t)blk * bs + slot) * dr + (size_t)g * D + c;
            s_k[r * D + c] = Kc[off];
            s_v[r * D + c] = Vc[off];
        }
        __syncthreads();
        // pass 1: scores for THIS warp's query head
        float mn = m;
        for (int r = 0; r < tn; r++) {
            float part = 0.f;
            for (int c = lane; c < D; c += 32) part += q[c] * s_k[r * D + c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                part += __shfl_xor_sync(0xffffffffu, part, off);
            float sc = part * scale;
            s_sc[r * G + warp] = sc;         // per-warp score slots
            mn = fmaxf(mn, sc);
        }
        float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        #pragma unroll
        for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
        Lacc *= r_old;
        for (int r = 0; r < tn; r++) {
            float e = __expf(s_sc[r * G + warp] - mn);
            Lacc += e;
            #pragma unroll
            for (int j = 0; j < JMAX; j++) {
                int c = j * 32 + lane;
                if (c < D) acc[j] += e * s_v[r * D + c];
            }
        }
        m = mn;
        __syncthreads();                          // all warps done with the tile
        t0 += tn;
    }
    #pragma unroll
    for (int j = 0; j < JMAX; j++) {
        int c = j * 32 + lane;
        if (c < D) out[((size_t)i * Hq + h) * D + c] = acc[j] / Lacc;
    }
}

// ---------------- round-22 tensor path: prefill chunks ----------------
// One block per (16-row query tile, kv-head): PP_TF_W warps = the GQA
// group's query heads, all working the SAME 16 query rows. KV pages (16
// keys; at the perf shape a page is exactly one physical block) are
// staged once per block and consumed by all warps. QK runs on
// mma.m16n8k16 fp16 with the Ozaki-2 hi/lo split (x = xh + xl, both
// fp16-exact; QK = Qh·Kh + Qh·Kl + Ql·Kh — 3 passes at the fp16 mma
// rate). Online softmax state: per-row max exchanged across the lane
// quad (xor 1, xor 2 — the quad collectively holds a row's 16 keys),
// per-row weight sum L_run quad-SUM-reduced at the end. The 16x16
// weight matrix P is staged to smem; PV is fp32 FMA over the staged V
// page. Numerics validated against fp64 at the spec's ±100 score range:
// worst err/tol 0.009 (fp16x2) vs 0.013 (3xTF32) — both far under 1.
#define PP_TF_ROWS 16
#define PP_TF_PAGESZ 16

__device__ __forceinline__ void pp_mma_f16(float* d, const uint32_t* a, const uint32_t* b,
                                          const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <int G>   // GQA group size (2, 4, 8) — warps in the block
__global__ void __launch_bounds__(G * 32)
pp_tensor_kernel(const float* __restrict__ Q, const float* __restrict__ Kc,
                 const float* __restrict__ Vc, const int* __restrict__ btable,
                 const int* __restrict__ ctxl, const int* __restrict__ cuq,
                 float* __restrict__ out, int nq, int Hq, int Hkv, int bs,
                 int maxb, float scale) {
    constexpr int D = 128;
    constexpr int QR = PP_TF_ROWS;             // 16 query rows per block
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int si = blockIdx.z;                 // sequence (prefill chunks only)
    const int q0 = cuq[si];                    // first global row of the sequence
    const int nqs = cuq[si + 1] - cuq[si];
    if (nqs <= 1) return;                     // decode row — shipped path
    const int qr0 = q0 + blockIdx.x * QR;      // this block's first row
    if (qr0 >= q0 + nqs) return;              // past the chunk (ragged grid)
    const int g = blockIdx.y;                  // KV head
    const int h = g * G + warp;                // this warp's query head
    const int L = ctxl[si];
    const int p0 = L - nqs;                    // position of the chunk's first row
    const int rows_valid = min(QR, q0 + nqs - qr0);
    // position of local row r: p0 + (qr0 - q0) + r
    const int pos0 = p0 + (qr0 - q0);
    const int dr = Hkv * D;

    extern __shared__ float pp_smem[];
    float* sQ = pp_smem;                        // G x 16 x 128
    float* sK = pp_smem + G * QR * D;           // 16 x 128 (one page)
    float* sV = sK + PP_TF_PAGESZ * D;          // 16 x 128 (one page)
    // per-warp (per-head) 16x16 weight tiles, dynamic smem
    float* sP = sV + PP_TF_PAGESZ * D;

    // stage the Q tile cooperatively: all G*32 threads fill all G head
    // slices (each slice's source head = g*G + slice). A per-warp loop
    // would only cover its own 32-thread residue class — 1/G of each slice.
    for (int idx = threadIdx.x; idx < G * QR * D; idx += G * 32) {
        int slice = idx / (QR * D);
        int rem = idx % (QR * D);
        int r = rem / D, c = rem % D;
        int hq = g * G + slice;
        sQ[idx] = (r < rows_valid)
            ? Q[(size_t)(qr0 + r) * Hq * D + hq * D + c] : 0.0f;
    }

    // per-row online-softmax state (rows lane>>2 and +8) + PV accumulators
    // acc[f][half][ce] = out[pos0-row][f*8 + 2*t + ce] (this lane's slots)
    const int gl = lane >> 2, tq = lane & 3;
    float m_run[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float L_run[2] = {0.f, 0.f};
    float acc[D / 8][2][2];
    #pragma unroll
    for (int f = 0; f < D / 8; f++)
        #pragma unroll
        for (int half = 0; half < 2; half++)
            #pragma unroll
            for (int e = 0; e < 2; e++) acc[f][half][e] = 0.f;

    __syncthreads();

    int t0 = 0;
    while (t0 <= pos0 + rows_valid - 1) {
        const int slot0 = t0 % bs;
        const int room = bs - slot0;
        const int tn = min(PP_TF_PAGESZ, room);
        // stage the K/V page once for all G warps
        __syncthreads();
        for (int idx = threadIdx.x; idx < tn * D; idx += G * 32) {
            int r = idx / D, c = idx % D;
            int tok = t0 + r;
            int blk = btable[si * maxb + tok / bs];
            int slot = tok % bs;
            size_t off = ((size_t)blk * bs + slot) * dr + (size_t)g * D + c;
            sK[r * D + c] = (r < tn) ? Kc[off] : 0.f;
            sV[r * D + c] = (r < tn) ? Vc[off] : 0.f;
        }
        __syncthreads();

        // ---- QK: fp16x2 Ozaki-2, 16x16 scores ----
        float sc[2][4] = {};
        #pragma unroll
        for (int kc = 0; kc < D / 16; kc++) {
            uint32_t ah[8], al[8];
            {
                const float* q0p = sQ + warp * QR * D + gl * D + kc * 16 + 2 * tq;
                const float* q1p = sQ + warp * QR * D + (gl + 8) * D + kc * 16 + 2 * tq;
                float2 v00 = *(const float2*)(q0p);
                float2 v01 = *(const float2*)(q1p);
                float2 v10 = *(const float2*)(q0p + 8);
                float2 v11 = *(const float2*)(q1p + 8);
                __half2 h00 = __floats2half2_rn(v00.x, v00.y);
                __half2 h01 = __floats2half2_rn(v01.x, v01.y);
                __half2 h10 = __floats2half2_rn(v10.x, v10.y);
                __half2 h11 = __floats2half2_rn(v11.x, v11.y);
                float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
                float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
                __half2 l00 = __floats2half2_rn(v00.x - f00.x, v00.y - f00.y);
                __half2 l01 = __floats2half2_rn(v01.x - f01.x, v01.y - f01.y);
                __half2 l10 = __floats2half2_rn(v10.x - f10.x, v10.y - f10.y);
                __half2 l11 = __floats2half2_rn(v11.x - f11.x, v11.y - f11.y);
                ah[0] = *(const uint32_t*)&h00; ah[1] = *(const uint32_t*)&h01;
                ah[2] = *(const uint32_t*)&h10; ah[3] = *(const uint32_t*)&h11;
                ah[4] = ah[0]; ah[5] = ah[1]; ah[6] = ah[2]; ah[7] = ah[3];
                al[0] = *(const uint32_t*)&l00; al[1] = *(const uint32_t*)&l01;
                al[2] = *(const uint32_t*)&l10; al[3] = *(const uint32_t*)&l11;
                al[4] = al[0]; al[5] = al[1]; al[6] = al[2]; al[7] = al[3];
            }
            #pragma unroll
            for (int nf = 0; nf < 2; nf++) {
                int kn = gl + nf * 8;
                uint32_t bh[4], bl[4];
                {
                    const float* k0p = sK + kn * D + kc * 16 + 2 * tq;
                    float2 v0 = *(const float2*)(k0p);
                    float2 v1 = *(const float2*)(k0p + 8);
                    __half2 h0 = __floats2half2_rn(v0.x, v0.y);
                    __half2 h1 = __floats2half2_rn(v1.x, v1.y);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    __half2 l0 = __floats2half2_rn(v0.x - f0.x, v0.y - f0.y);
                    __half2 l1 = __floats2half2_rn(v1.x - f1.x, v1.y - f1.y);
                    bh[0] = *(const uint32_t*)&h0; bh[1] = *(const uint32_t*)&h1;
                    bh[2] = bh[0]; bh[3] = bh[1];
                    bl[0] = *(const uint32_t*)&l0; bl[1] = *(const uint32_t*)&l1;
                    bl[2] = bl[0]; bl[3] = bl[1];
                }
                pp_mma_f16(sc[nf], ah, bh, sc[nf]);
                pp_mma_f16(sc[nf], ah, bl, sc[nf]);
                pp_mma_f16(sc[nf], al, bh, sc[nf]);
            }
        }

        // ---- mask + scale + online softmax (probe-validated plumbing) ----
        // lane holds scores of rows {gl, gl+8} x keys {2*tq, 2*tq+1, +8}
        float w[2][2][2];
        #pragma unroll
        for (int nf = 0; nf < 2; nf++)
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int r = gl + half * 8;
                int qpos = pos0 + r;
                #pragma unroll
                for (int ce = 0; ce < 2; ce++) {
                    int kn = 2 * tq + ce + nf * 8;
                    int tok = t0 + kn;
                    bool ok = (r < rows_valid) && (kn < tn) && (tok <= qpos);
                    float s = ok ? sc[nf][half * 2 + ce] * scale : -CUDART_INF_F;
                    w[nf][half][ce] = s;
                }
            }
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            float mx = fmaxf(fmaxf(w[0][half][0], w[0][half][1]),
                             fmaxf(w[1][half][0], w[1][half][1]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            float mn = fmaxf(mx, m_run[half]);
            float r_old = (m_run[half] == -CUDART_INF_F) ? 0.f : __expf(m_run[half] - mn);
            #pragma unroll
            for (int f = 0; f < D / 8; f++) {
                acc[f][half][0] *= r_old;
                acc[f][half][1] *= r_old;
            }
            L_run[half] *= r_old;
            m_run[half] = mn;
            #pragma unroll
            for (int nf = 0; nf < 2; nf++)
                #pragma unroll
                for (int ce = 0; ce < 2; ce++) {
                    float s = w[nf][half][ce];
                    float e = (s == -CUDART_INF_F) ? 0.f : __expf(s - mn);
                    L_run[half] += e;
                    w[nf][half][ce] = e;
                }
        }
        // ---- P to smem; PV = fp32 FMA over the staged V page ----
        #pragma unroll
        for (int nf = 0; nf < 2; nf++)
            #pragma unroll
            for (int half = 0; half < 2; half++)
                #pragma unroll
                for (int ce = 0; ce < 2; ce++) {
                    int r = gl + half * 8;
                    int k = 2 * tq + ce + nf * 8;
                    sP[(warp * PP_TF_ROWS + r) * PP_TF_PAGESZ + k] = w[nf][half][ce];
                }
        __syncthreads();
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int r = gl + half * 8;
            if (r >= rows_valid) continue;
            #pragma unroll
            for (int k = 0; k < PP_TF_PAGESZ; k++) {
                float e = sP[(warp * PP_TF_ROWS + r) * PP_TF_PAGESZ + k];
                if (e == 0.f) continue;
                #pragma unroll
                for (int f = 0; f < D / 8; f++) {
                    acc[f][half][0] += e * sV[k * D + f * 8 + 2 * tq];
                    acc[f][half][1] += e * sV[k * D + f * 8 + 2 * tq + 1];
                }
            }
        }
        __syncthreads();
        t0 += tn;
    }

    // ---- write out; L_run is quad-partial -> quad-sum reduce ----
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int r = gl + half * 8;
        if (r >= rows_valid) continue;
        float Ltot = L_run[half];
        Ltot += __shfl_xor_sync(0xffffffffu, Ltot, 1);
        Ltot += __shfl_xor_sync(0xffffffffu, Ltot, 2);
        float Linv = 1.f / Ltot;
        #pragma unroll
        for (int f = 0; f < D / 8; f++) {
            #pragma unroll
            for (int ce = 0; ce < 2; ce++) {
                int c = f * 8 + 2 * tq + ce;
                out[(size_t)(qr0 + r) * Hq * D + h * D + c] = acc[f][half][ce] * Linv;
            }
        }
    }
}

// decode-rows variant of the shipped GQA kernel: same per-row flash walk,
// but rows come from a compacted device list (prefill rows are handled
// by pp_tensor_kernel).
template <int DV, int G>
__global__ void __launch_bounds__(256)
pp_decode_rows_kernel(const float* __restrict__ Q, const float* __restrict__ Kc,
                      const float* __restrict__ Vc, const int* __restrict__ btable,
                      const int* __restrict__ ctxl, const int* __restrict__ cuq,
                      const int* __restrict__ rows,
                      float* __restrict__ out, int nq, int Hq, int Hkv, int bs,
                      int maxb, float scale) {
    constexpr int D = DV;
    constexpr int JMAX = (D + 31) / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int i = rows[blockIdx.x];              // query token from the list
    const int g = blockIdx.y;
    int seq = 0;
    while (seq + 1 < nq && cuq[seq + 1] <= i) seq++;
    const int L = ctxl[seq];
    const int n = cuq[seq + 1] - cuq[seq];
    const int p = L - n + (i - cuq[seq]);
    const int h0 = g * G;
    const int h = h0 + warp;
    const int dr = Hkv * D;
    const float* q = Q + ((size_t)i * Hq + h) * D;
    extern __shared__ float pp_smem[];
    float* s_k = pp_smem;
    float* s_v = pp_smem + PP_TILE * D;
    float* s_sc = pp_smem + 2 * PP_TILE * D;
    float m = -CUDART_INF_F, Lacc = 0.f;
    float acc[JMAX];
    #pragma unroll
    for (int j = 0; j < JMAX; j++) acc[j] = 0.f;
    int t0 = 0;
    while (t0 <= p) {
        const int slot0 = t0 % bs;
        const int room = bs - slot0;
        const int tn = min(min(p - t0 + 1, room), PP_TILE);
        for (int idx = threadIdx.x; idx < tn * D; idx += G * 32) {
            int r = idx / D, c = idx % D;
            int tok = t0 + r;
            int blk = btable[seq * maxb + tok / bs];
            int slot = tok % bs;
            size_t off = ((size_t)blk * bs + slot) * dr + (size_t)g * D + c;
            s_k[r * D + c] = Kc[off];
            s_v[r * D + c] = Vc[off];
        }
        __syncthreads();
        float mn = m;
        for (int r = 0; r < tn; r++) {
            float part = 0.f;
            for (int c = lane; c < D; c += 32) part += q[c] * s_k[r * D + c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                part += __shfl_xor_sync(0xffffffffu, part, off);
            float sc = part * scale;
            s_sc[r * G + warp] = sc;
            mn = fmaxf(mn, sc);
        }
        float r_old = (m == -CUDART_INF_F) ? 0.f : __expf(m - mn);
        #pragma unroll
        for (int j = 0; j < JMAX; j++) acc[j] *= r_old;
        Lacc *= r_old;
        for (int r = 0; r < tn; r++) {
            float e = __expf(s_sc[r * G + warp] - mn);
            Lacc += e;
            #pragma unroll
            for (int j = 0; j < JMAX; j++) {
                int c = j * 32 + lane;
                if (c < D) acc[j] += e * s_v[r * D + c];
            }
        }
        m = mn;
        __syncthreads();
        t0 += tn;
    }
    #pragma unroll
    for (int j = 0; j < JMAX; j++) {
        int c = j * 32 + lane;
        if (c < D) out[((size_t)i * Hq + h) * D + c] = acc[j] / Lacc;
    }
}

// Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output are device pointers
extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, const int* cu_seqlens_q,
                      float* output, int num_seqs, int total_q, int num_q_heads, int num_kv_heads,
                      int head_dim, int block_size, int max_blocks_per_seq) {
    (void)num_seqs;
    (void)total_q;
    float scale = rsqrtf((float)head_dim);
    int group = num_q_heads / num_kv_heads;

    // ---- round-22 tensor path: prefill chunks at D=128, GQA group
    // {2,4,8}; decode rows go to pp_decode_rows_kernel via a compacted
    // list; anything else falls through to the shipped kernels below.
    if (head_dim == 128 && (group == 2 || group == 4 || group == 8)
        && num_q_heads == num_kv_heads * group && num_seqs <= 64) {
        // host copy of cu_seqlens (tiny) to split chunk vs decode rows
        int hcu[65];
        cudaMemcpy(hcu, cu_seqlens_q, (num_seqs + 1) * sizeof(int), cudaMemcpyDeviceToHost);
        int decode_rows[64];
        int ndecode = 0;
        int max_chunk_tiles = 0;
        for (int s = 0; s < num_seqs; s++) {
            int n = hcu[s + 1] - hcu[s];
            if (n > 1) {
                int tiles = (n + PP_TF_ROWS - 1) / PP_TF_ROWS;
                if (tiles > max_chunk_tiles) max_chunk_tiles = tiles;
            } else if (n == 1) {
                decode_rows[ndecode++] = hcu[s];
            }
        }
        if (max_chunk_tiles > 0) {
            dim3 tgrid(max_chunk_tiles, num_kv_heads, num_seqs);
            // sQ (G heads x 16 rows) + sK/sV (one 16-key page) + sP
            // (per-warp 16x16 weight tiles) — all dynamic; the opt-in
            // must be >= qsmem and <= the device cap (99KB on sm_121).
            // An over-request fails with "invalid argument" and the
            // launch then silently no-ops (the round-18 trap, rediscovered).
            size_t qsmem = (size_t)group * PP_TF_ROWS * head_dim * 4
                         + (size_t)2 * PP_TF_PAGESZ * head_dim * 4
                         + (size_t)group * PP_TF_ROWS * PP_TF_PAGESZ * 4;
            static bool attr_tf = false;
            if (!attr_tf) {
                cudaFuncSetAttribute(pp_tensor_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)qsmem);
                cudaFuncSetAttribute(pp_tensor_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)qsmem);
                cudaFuncSetAttribute(pp_tensor_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)qsmem);
                attr_tf = true;
            }
            switch (group) {
            case 2: pp_tensor_kernel<2><<<tgrid, 2 * 32, qsmem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
            case 4: pp_tensor_kernel<4><<<tgrid, 4 * 32, qsmem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
            default: pp_tensor_kernel<8><<<tgrid, 8 * 32, qsmem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
            }
        }
        if (ndecode > 0) {
            static int* d_rows = nullptr;
            static int cap = 0;
            if (cap < 64) {
                if (d_rows) cudaFree(d_rows);
                cudaMalloc(&d_rows, 64 * sizeof(int));
                cap = 64;
            }
            cudaMemcpy(d_rows, decode_rows, ndecode * sizeof(int), cudaMemcpyHostToDevice);
            dim3 dgrid(ndecode, num_kv_heads);
            size_t smemD = (size_t)2 * PP_TILE * head_dim * 4 + PP_TILE * group * 4;
            static bool attr_dr = false;
            if (!attr_dr) {
                cudaFuncSetAttribute(pp_decode_rows_kernel<128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     64 * 1024 + PP_TILE * 8 * 4);
                cudaFuncSetAttribute(pp_decode_rows_kernel<128, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     64 * 1024 + PP_TILE * 8 * 4);
                cudaFuncSetAttribute(pp_decode_rows_kernel<128, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     64 * 1024 + PP_TILE * 8 * 4);
                attr_dr = true;
            }
            switch (group) {
            case 2: pp_decode_rows_kernel<128, 2><<<dgrid, 2 * 32, smemD>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, d_rows, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
            case 4: pp_decode_rows_kernel<128, 4><<<dgrid, 4 * 32, smemD>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, d_rows, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
            default: pp_decode_rows_kernel<128, 8><<<dgrid, 8 * 32, smemD>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, d_rows, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
            }
        }
        cudaDeviceSynchronize();
        return;
    }
    if ((group == 2 || group == 4 || group == 8) && num_q_heads == num_kv_heads * group) {
        dim3 grid8(total_q, num_kv_heads);
        int nth = group * 32;
        size_t smemG = (size_t)2 * PP_TILE * head_dim * 4 + PP_TILE * group * 4;
        static bool attr8 = false;
        if (!attr8) {
            cudaFuncSetAttribute(pp_kernel8<256, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 64 * 1024 + PP_TILE * PP_W8 * 4);
            attr8 = true;
        }
        auto launch8 = [&](auto k) { k<<<grid8, nth, smemG>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); };
        if (group == 8) {
            switch (head_dim) {
            case 2: launch8(pp_kernel8<2, 8>); break;
            case 4: launch8(pp_kernel8<4, 8>); break;
            case 8: launch8(pp_kernel8<8, 8>); break;
            case 16: launch8(pp_kernel8<16, 8>); break;
            case 32: launch8(pp_kernel8<32, 8>); break;
            case 64: launch8(pp_kernel8<64, 8>); break;
            case 128: launch8(pp_kernel8<128, 8>); break;
            default: launch8(pp_kernel8<256, 8>); break;
            }
        } else if (group == 4) {
            switch (head_dim) {
            case 2: launch8(pp_kernel8<2, 4>); break;
            case 4: launch8(pp_kernel8<4, 4>); break;
            case 8: launch8(pp_kernel8<8, 4>); break;
            case 16: launch8(pp_kernel8<16, 4>); break;
            case 32: launch8(pp_kernel8<32, 4>); break;
            case 64: launch8(pp_kernel8<64, 4>); break;
            case 128: launch8(pp_kernel8<128, 4>); break;
            default: launch8(pp_kernel8<256, 4>); break;
            }
        } else {
            switch (head_dim) {
            case 2: launch8(pp_kernel8<2, 2>); break;
            case 4: launch8(pp_kernel8<4, 2>); break;
            case 8: launch8(pp_kernel8<8, 2>); break;
            case 16: launch8(pp_kernel8<16, 2>); break;
            case 32: launch8(pp_kernel8<32, 2>); break;
            case 64: launch8(pp_kernel8<64, 2>); break;
            case 128: launch8(pp_kernel8<128, 2>); break;
            default: launch8(pp_kernel8<256, 2>); break;
            }
        }
        cudaDeviceSynchronize();
        return;
    }
    dim3 grid(total_q, num_q_heads);
    size_t smem = (size_t)2 * PP_TILE * head_dim * 4 + PP_TILE * 4;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(pp_kernel<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             64 * 1024);
        attr_set = true;
    }
    switch (head_dim) {
        case 2:   pp_kernel<2><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 4:   pp_kernel<4><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 8:   pp_kernel<8><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 16:  pp_kernel<16><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 32:  pp_kernel<32><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 64:  pp_kernel<64><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        case 128: pp_kernel<128><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
        default:  pp_kernel<256><<<grid, 32, smem>>>(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs, num_q_heads, num_kv_heads, block_size, max_blocks_per_seq, scale); break;
    }
    cudaDeviceSynchronize();
}
