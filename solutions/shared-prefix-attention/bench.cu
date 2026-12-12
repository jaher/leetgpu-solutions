// Perf: Shared-Prefix Cascade Attention — upstream perf shape
// B=16, H=32, P=4096, L=256, D=128 (tol 1e-4).
// Variants:
//   v1: warp-per-query-row online softmax (shipped design), 8 rows/block
//   v2: 4 rows/block (more blocks resident; fewer rows per block)
//   v3: 16 rows/block (fewer blocks; more ILP per block)
//   v4: warp-per-row with __ldg on K/V rows (read-only cache hint)
// Not applicable (documented in transcript.md): WMMA — the causal mask +
// online-softmax rescale make fixed 16x16 tile fragments awkward here and
// scores must match softmax semantics at 1e-4 with tf32 rejected; smem
// staging of the shared prefix — P*D = 2MB fp32 exceeds the 128KB smem.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

__global__ void spa_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                           const float* K_suffix, const float* V_suffix, float* output, int B,
                           int H, int P, int L, int D) {
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int bhh = blockIdx.x;
    int row_base = blockIdx.y * block_rows;
    if (bhh >= B * H) return;
    int b = bhh / H;
    int h = bhh % H;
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

// v4: same as v1 but with __ldg loads on K/V rows
__global__ void spa_ldg_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                               const float* K_suffix, const float* V_suffix, float* output, int B,
                               int H, int P, int L, int D) {
    int block_rows = blockDim.x / 32;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int bhh = blockIdx.x;
    int row_base = blockIdx.y * block_rows;
    if (bhh >= B * H) return;
    int b = bhh / H;
    int h = bhh % H;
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
                if (idx < D) part += qv[t] * __ldg(&krow[idx]);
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
                if (idx < D) acc[t] = acc[t] * scale_old + w_new * __ldg(&vrow[idx]);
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

// v5: block-tiled FlashAttention — 64 query rows per 256-thread block,
// key tiles of 32 staged in shared memory, score tile computed
// cooperatively, per-row online-softmax stats by one thread, V-acc with
// 16 slice-threads per row reading staged weights. Keys read once per
// block (64 rows share the stream) instead of once per row.
#define TROWS 32
#define TKEYS 16

__global__ void spa_tiled_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                                 const float* K_suffix, const float* V_suffix, float* output,
                                 int B, int H, int P, int L, int D) {
    int bhh = blockIdx.x;
    int row_base = blockIdx.y * TROWS;
    if (bhh >= B * H) return;
    int b = bhh / H;
    int h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;

    __shared__ float s_k[TKEYS][128];
    __shared__ float s_v[TKEYS][128];
    __shared__ float s_score[TROWS][TKEYS];
    __shared__ float s_w[TROWS][TKEYS];
    __shared__ float s_acc[TROWS][128];
    __shared__ float s_m[TROWS];
    __shared__ float s_sum[TROWS];
    __shared__ float s_scale[TROWS];

    int tid = threadIdx.x;

    for (int part = tid; part < TROWS * 16; part += blockDim.x) {
        int r = part / 16;
        int sl = part % 16;
        if (row_base + r < L) {
            if (sl == 0) {
                s_m[r] = -INFINITY;
                s_sum[r] = 0.0f;
            }
            for (int t = 0; t < 8; t++) {
                int d = sl * 8 + t;
                if (d < D) s_acc[r][d] = 0.0f;
            }
        }
    }
    __syncthreads();

    int total_keys = P + L;
    for (int kt = 0; kt < total_keys; kt += TKEYS) {
        for (int part = tid; part < TKEYS * (D / 4); part += blockDim.x) {
            int kk = part / (D / 4);
            int d4 = part % (D / 4);
            int j = kt + kk;
            float4 kv, vv;
            if (j < P) {
                kv = *((const float4*)(kp + (size_t)j * D) + d4);
                vv = *((const float4*)(vp + (size_t)j * D) + d4);
            } else if (j < P + L) {
                int jj = j - P;
                kv = *((const float4*)(ks_b + (size_t)jj * D) + d4);
                vv = *((const float4*)(vs_b + (size_t)jj * D) + d4);
            } else {
                kv = make_float4(0.f, 0.f, 0.f, 0.f);
                vv = kv;
            }
            *((float4*)&s_k[kk][d4 * 4]) = kv;
            *((float4*)&s_v[kk][d4 * 4]) = vv;
        }
        __syncthreads();

        // score phase: thread computes dots for (row, key) pairs
        for (int part = tid; part < TROWS * TKEYS; part += blockDim.x) {
            int r = part / TKEYS;
            int kk = part % TKEYS;
            int i = row_base + r;
            int j = kt + kk;
            float dot = 0.0f;
            bool vis = (i < L) && (j < P + i + 1);
            if (vis) {
                const float* qrow = q_b + (size_t)i * D;
                for (int d = 0; d < D; d++) dot += qrow[d] * s_k[kk][d];
                s_score[r][kk] = dot * rsqrtf((float)D);
            } else {
                s_score[r][kk] = -INFINITY;
            }
        }
        __syncthreads();

        // stats phase: one thread per row folds the 32 new scores
        for (int r = tid; r < TROWS; r += blockDim.x) {
            int i = row_base + r;
            if (i >= L) continue;
            float m_old = s_m[r];
            float m2 = m_old;
            for (int kk = 0; kk < TKEYS; kk++) m2 = fmaxf(m2, s_score[r][kk]);
            float scale_old = (m_old == -INFINITY) ? 0.0f : expf(m_old - m2);
            float sum2 = s_sum[r] * scale_old;
            for (int kk = 0; kk < TKEYS; kk++) {
                float w = expf(s_score[r][kk] - m2);
                s_w[r][kk] = w;
                sum2 += w;
            }
            s_m[r] = m2;
            s_sum[r] = sum2;
            s_scale[r] = scale_old;
        }
        __syncthreads();

        // acc phase: 16 slice-threads per row; scale then accumulate
        for (int part = tid; part < TROWS * 16; part += blockDim.x) {
            int r = part / 16;
            int sl = part % 16;
            int i = row_base + r;
            if (i >= L) continue;
            float sc = s_scale[r];
            for (int t = 0; t < 8; t++) {
                int d = sl * 8 + t;
                if (d < D) s_acc[r][d] *= sc;
            }
            for (int kk = 0; kk < TKEYS; kk++) {
                float w = s_w[r][kk];
                if (w == 0.0f) continue;
                for (int t = 0; t < 8; t++) {
                    int d = sl * 8 + t;
                    if (d < D) s_acc[r][d] += w * s_v[kk][d];
                }
            }
        }
        __syncthreads();
    }

    for (int part = tid; part < TROWS * 16; part += blockDim.x) {
        int r = part / 16;
        int sl = part % 16;
        int i = row_base + r;
        if (i >= L) continue;
        float inv = 1.0f / s_sum[r];
        for (int t = 0; t < 8; t++) {
            int d = sl * 8 + t;
            if (d < D)
                output[((size_t)b * H + h) * L * D + (size_t)i * D + d] = s_acc[r][d] * inv;
        }
    }
}


// v6: v5 + Q rows staged in smem once per block + dynamic shared memory
// (68KB opt-in) + larger key tile (32). Score-phase dots now read Q from
// smem, not global.
#define TROWSQ 32
#define TKEYSQ 32

__global__ void spa_tiled_q_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                                   const float* K_suffix, const float* V_suffix, float* output,
                                   int B, int H, int P, int L, int D) {
    extern __shared__ float dyn[];
    float* s_q = dyn;                    // TROWSQ * D
    float* s_k = s_q + TROWSQ * D;       // TKEYSQ * D
    float* s_v = s_k + TKEYSQ * D;       // TKEYSQ * D
    float* s_acc = s_v + TKEYSQ * D;     // TROWSQ * D
    float* s_score = s_acc + TROWSQ * D; // TROWSQ * TKEYSQ
    float* s_w = s_score + TROWSQ * TKEYSQ;
    float* s_stats = s_w + TROWSQ * TKEYSQ;  // m[0], sum[1], scale[2] per row → 3*TROWSQ

    int bhh = blockIdx.x;
    int row_base = blockIdx.y * TROWSQ;
    if (bhh >= B * H) return;
    int b = bhh / H;
    int h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;

    int tid = threadIdx.x;
    // stage Q rows + init acc/stats
    for (int part = tid; part < TROWSQ * (D / 4); part += blockDim.x) {
        int r = part / (D / 4);
        int d4 = part % (D / 4);
        int i = row_base + r;
        float4 qv = (i < L) ? *((const float4*)(q_b + (size_t)i * D) + d4)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
        *((float4*)(s_q + r * D) + d4) = qv;
        if (d4 == 0) {
            s_stats[r * 3] = -INFINITY;
            s_stats[r * 3 + 1] = 0.0f;
        }
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        *((float4*)(s_acc + r * D) + d4) = z;
    }
    __syncthreads();

    int total_keys = P + L;
    for (int kt = 0; kt < total_keys; kt += TKEYSQ) {
        for (int part = tid; part < TKEYSQ * (D / 4); part += blockDim.x) {
            int kk = part / (D / 4);
            int d4 = part % (D / 4);
            int j = kt + kk;
            float4 kv, vv;
            if (j < P) {
                kv = *((const float4*)(kp + (size_t)j * D) + d4);
                vv = *((const float4*)(vp + (size_t)j * D) + d4);
            } else if (j < P + L) {
                int jj = j - P;
                kv = *((const float4*)(ks_b + (size_t)jj * D) + d4);
                vv = *((const float4*)(vs_b + (size_t)jj * D) + d4);
            } else {
                kv = make_float4(0.f, 0.f, 0.f, 0.f);
                vv = kv;
            }
            *((float4*)(s_k + kk * D) + d4) = kv;
            *((float4*)(s_v + kk * D) + d4) = vv;
        }
        __syncthreads();

        // score phase: thread handles 4 (row,key) dots; Q from smem
        for (int part = tid; part < TROWSQ * TKEYSQ; part += blockDim.x) {
            int r = part / TKEYSQ;
            int kk = part % TKEYSQ;
            int i = row_base + r;
            int j = kt + kk;
            bool vis = (i < L) && (j < P + i + 1);
            float dot = 0.0f;
            if (vis) {
                const float* qrow = s_q + r * D;
                const float* krow = s_k + kk * D;
                for (int d = 0; d < D; d++) dot += qrow[d] * krow[d];
                dot *= rsqrtf((float)D);
            }
            s_score[r * TKEYSQ + kk] = vis ? dot : -INFINITY;
        }
        __syncthreads();

        // stats phase
        for (int r = tid; r < TROWSQ; r += blockDim.x) {
            int i = row_base + r;
            if (i >= L) continue;
            float m_old = s_stats[r * 3];
            float m2 = m_old;
            for (int kk = 0; kk < TKEYSQ; kk++) m2 = fmaxf(m2, s_score[r * TKEYSQ + kk]);
            float scale_old = (m_old == -INFINITY) ? 0.0f : expf(m_old - m2);
            float sum2 = s_stats[r * 3 + 1] * scale_old;
            for (int kk = 0; kk < TKEYSQ; kk++) {
                float w = expf(s_score[r * TKEYSQ + kk] - m2);
                s_w[r * TKEYSQ + kk] = w;
                sum2 += w;
            }
            s_stats[r * 3] = m2;
            s_stats[r * 3 + 1] = sum2;
            s_stats[r * 3 + 2] = scale_old;
        }
        __syncthreads();

        // acc phase: 4 slice-threads per row (32 slices of 32 D)
        for (int part = tid; part < TROWSQ * (D / 4); part += blockDim.x) {
            int r = part / (D / 4);
            int d4 = part % (D / 4);
            int i = row_base + r;
            if (i >= L) continue;
            float sc = s_stats[r * 3 + 2];
            float* acc = s_acc + r * D + d4 * 4;
            acc[0] *= sc; acc[1] *= sc; acc[2] *= sc; acc[3] *= sc;
            for (int kk = 0; kk < TKEYSQ; kk++) {
                float w = s_w[r * TKEYSQ + kk];
                if (w == 0.0f) continue;
                const float* vv = s_v + kk * D + d4 * 4;
                acc[0] += w * vv[0]; acc[1] += w * vv[1];
                acc[2] += w * vv[2]; acc[3] += w * vv[3];
            }
        }
        __syncthreads();
    }

    for (int part = tid; part < TROWSQ * (D / 4); part += blockDim.x) {
        int r = part / (D / 4);
        int d4 = part % (D / 4);
        int i = row_base + r;
        if (i >= L) continue;
        float inv = 1.0f / s_stats[r * 3 + 1];
        float* acc = s_acc + r * D + d4 * 4;
        float4 o = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
        *((float4*)(output + ((size_t)b * H + h) * L * D + (size_t)i * D) + d4) = o;
    }
}


// v7: v5 structure, TKEYS=64 dynamic smem, dot unrolled by 4 with 4
// accumulators to break the serial dependency chain, acc phase unrolled
// x4 as well.
#define TROWS7 32
#define TKEYS7 64

__global__ void spa_tiled_u_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                                   const float* K_suffix, const float* V_suffix, float* output,
                                   int B, int H, int P, int L, int D) {
    extern __shared__ float dyn[];
    float* s_k = dyn;                     // TKEYS7 * D
    float* s_v = s_k + TKEYS7 * D;        // TKEYS7 * D
    float* s_acc = s_v + TKEYS7 * D;      // TROWS7 * D
    float* s_score = s_acc + TROWS7 * D;  // TROWS7 * TKEYS7
    float* s_w = s_score + TROWS7 * TKEYS7;
    float* s_stats = s_w + TROWS7 * TKEYS7;  // 3 per row

    int bhh = blockIdx.x;
    int row_base = blockIdx.y * TROWS7;
    if (bhh >= B * H) return;
    int b = bhh / H;
    int h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;

    int tid = threadIdx.x;
    for (int part = tid; part < TROWS7 * (D / 4); part += blockDim.x) {
        int r = part / (D / 4);
        int d4 = part % (D / 4);
        int i = row_base + r;
        if (d4 == 0) {
            s_stats[r * 3] = -INFINITY;
            s_stats[r * 3 + 1] = 0.0f;
        }
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < L) *((float4*)(s_acc + r * D) + d4) = z;
    }
    __syncthreads();

    int total_keys = P + L;
    for (int kt = 0; kt < total_keys; kt += TKEYS7) {
        for (int part = tid; part < TKEYS7 * (D / 4); part += blockDim.x) {
            int kk = part / (D / 4);
            int d4 = part % (D / 4);
            int j = kt + kk;
            float4 kv, vv;
            if (j < P) {
                kv = *((const float4*)(kp + (size_t)j * D) + d4);
                vv = *((const float4*)(vp + (size_t)j * D) + d4);
            } else if (j < P + L) {
                int jj = j - P;
                kv = *((const float4*)(ks_b + (size_t)jj * D) + d4);
                vv = *((const float4*)(vs_b + (size_t)jj * D) + d4);
            } else {
                kv = make_float4(0.f, 0.f, 0.f, 0.f);
                vv = kv;
            }
            *((float4*)(s_k + kk * D) + d4) = kv;
            *((float4*)(s_v + kk * D) + d4) = vv;
        }
        __syncthreads();

        // score phase: qrow re-read per dot from L1; unrolled x4
        for (int part = tid; part < TROWS7 * TKEYS7; part += blockDim.x) {
            int r = part / TKEYS7;
            int kk = part % TKEYS7;
            int i = row_base + r;
            int j = kt + kk;
            bool vis = (i < L) && (j < P + i + 1);
            float dot = 0.0f;
            if (vis) {
                const float* qrow = q_b + (size_t)i * D;
                const float* krow = s_k + kk * D;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                int d = 0;
                for (; d + 3 < D; d += 4) {
                    d0 += qrow[d] * krow[d];
                    d1 += qrow[d + 1] * krow[d + 1];
                    d2 += qrow[d + 2] * krow[d + 2];
                    d3 += qrow[d + 3] * krow[d + 3];
                }
                for (; d < D; d++) d0 += qrow[d] * krow[d];
                dot = (d0 + d1) + (d2 + d3);
                dot *= rsqrtf((float)D);
            }
            s_score[r * TKEYS7 + kk] = vis ? dot : -INFINITY;
        }
        __syncthreads();

        for (int r = tid; r < TROWS7; r += blockDim.x) {
            int i = row_base + r;
            if (i >= L) continue;
            float m_old = s_stats[r * 3];
            float m2 = m_old;
            for (int kk = 0; kk < TKEYS7; kk++) m2 = fmaxf(m2, s_score[r * TKEYS7 + kk]);
            float scale_old = (m_old == -INFINITY) ? 0.0f : expf(m_old - m2);
            float sum2 = s_stats[r * 3 + 1] * scale_old;
            for (int kk = 0; kk < TKEYS7; kk++) {
                float w = expf(s_score[r * TKEYS7 + kk] - m2);
                s_w[r * TKEYS7 + kk] = w;
                sum2 += w;
            }
            s_stats[r * 3] = m2;
            s_stats[r * 3 + 1] = sum2;
            s_stats[r * 3 + 2] = scale_old;
        }
        __syncthreads();

        for (int part = tid; part < TROWS7 * (D / 4); part += blockDim.x) {
            int r = part / (D / 4);
            int d4 = part % (D / 4);
            int i = row_base + r;
            if (i >= L) continue;
            float sc = s_stats[r * 3 + 2];
            float* acc = s_acc + r * D + d4 * 4;
            acc[0] *= sc; acc[1] *= sc; acc[2] *= sc; acc[3] *= sc;
            for (int kk = 0; kk < TKEYS7; kk++) {
                float w = s_w[r * TKEYS7 + kk];
                if (w == 0.0f) continue;
                const float* vv = s_v + kk * D + d4 * 4;
                acc[0] += w * vv[0]; acc[1] += w * vv[1];
                acc[2] += w * vv[2]; acc[3] += w * vv[3];
            }
        }
        __syncthreads();
    }

    for (int part = tid; part < TROWS7 * (D / 4); part += blockDim.x) {
        int r = part / (D / 4);
        int d4 = part % (D / 4);
        int i = row_base + r;
        if (i >= L) continue;
        float inv = 1.0f / s_stats[r * 3 + 1];
        float* acc = s_acc + r * D + d4 * 4;
        float4 o = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
        *((float4*)(output + ((size_t)b * H + h) * L * D + (size_t)i * D) + d4) = o;
    }
}


// v8: v5 tile sizes (32 rows, 16 keys) + Q staged in smem + dot unrolled
// x4 (dynamic smem, 52KB).
#define TR8 32
#define TK8 16

__global__ void spa_v8_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                              const float* K_suffix, const float* V_suffix, float* output,
                              int B, int H, int P, int L, int D) {
    extern __shared__ float dyn[];
    float* s_q = dyn;                    // TR8 * D
    float* s_k = s_q + TR8 * D;          // TK8 * D
    float* s_v = s_k + TK8 * D;          // TK8 * D
    float* s_acc = s_v + TK8 * D;        // TR8 * D
    float* s_score = s_acc + TR8 * D;    // TR8 * TK8
    float* s_w = s_score + TR8 * TK8;
    float* s_stats = s_w + TR8 * TK8;    // 3 per row

    int bhh = blockIdx.x;
    int row_base = blockIdx.y * TR8;
    if (bhh >= B * H) return;
    int b = bhh / H;
    int h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;

    int tid = threadIdx.x;
    for (int part = tid; part < TR8 * (D / 4); part += blockDim.x) {
        int r = part / (D / 4);
        int d4 = part % (D / 4);
        int i = row_base + r;
        if (i < L) {
            float4 qv = *((const float4*)(q_b + (size_t)i * D) + d4);
            *((float4*)(s_q + r * D) + d4) = qv;
        }
        if (d4 == 0) {
            s_stats[r * 3] = -INFINITY;
            s_stats[r * 3 + 1] = 0.0f;
        }
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < L) *((float4*)(s_acc + r * D) + d4) = z;
    }
    __syncthreads();

    int total_keys = P + L;
    for (int kt = 0; kt < total_keys; kt += TK8) {
        for (int part = tid; part < TK8 * (D / 4); part += blockDim.x) {
            int kk = part / (D / 4);
            int d4 = part % (D / 4);
            int j = kt + kk;
            float4 kv, vv;
            if (j < P) {
                kv = *((const float4*)(kp + (size_t)j * D) + d4);
                vv = *((const float4*)(vp + (size_t)j * D) + d4);
            } else if (j < P + L) {
                int jj = j - P;
                kv = *((const float4*)(ks_b + (size_t)jj * D) + d4);
                vv = *((const float4*)(vs_b + (size_t)jj * D) + d4);
            } else {
                kv = make_float4(0.f, 0.f, 0.f, 0.f);
                vv = kv;
            }
            *((float4*)(s_k + kk * D) + d4) = kv;
            *((float4*)(s_v + kk * D) + d4) = vv;
        }
        __syncthreads();

        for (int part = tid; part < TR8 * TK8; part += blockDim.x) {
            int r = part / TK8;
            int kk = part % TK8;
            int i = row_base + r;
            int j = kt + kk;
            bool vis = (i < L) && (j < P + i + 1);
            float dot = 0.0f;
            if (vis) {
                const float* qrow = s_q + r * D;
                const float* krow = s_k + kk * D;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                int d = 0;
                for (; d + 3 < D; d += 4) {
                    d0 += qrow[d] * krow[d];
                    d1 += qrow[d + 1] * krow[d + 1];
                    d2 += qrow[d + 2] * krow[d + 2];
                    d3 += qrow[d + 3] * krow[d + 3];
                }
                for (; d < D; d++) d0 += qrow[d] * krow[d];
                dot = (d0 + d1) + (d2 + d3);
                dot *= rsqrtf((float)D);
            }
            s_score[r * TK8 + kk] = vis ? dot : -INFINITY;
        }
        __syncthreads();

        for (int r = tid; r < TR8; r += blockDim.x) {
            int i = row_base + r;
            if (i >= L) continue;
            float m_old = s_stats[r * 3];
            float m2 = m_old;
            for (int kk = 0; kk < TK8; kk++) m2 = fmaxf(m2, s_score[r * TK8 + kk]);
            float scale_old = (m_old == -INFINITY) ? 0.0f : expf(m_old - m2);
            float sum2 = s_stats[r * 3 + 1] * scale_old;
            for (int kk = 0; kk < TK8; kk++) {
                float w = expf(s_score[r * TK8 + kk] - m2);
                s_w[r * TK8 + kk] = w;
                sum2 += w;
            }
            s_stats[r * 3] = m2;
            s_stats[r * 3 + 1] = sum2;
            s_stats[r * 3 + 2] = scale_old;
        }
        __syncthreads();

        for (int part = tid; part < TR8 * (D / 4); part += blockDim.x) {
            int r = part / (D / 4);
            int d4 = part % (D / 4);
            int i = row_base + r;
            if (i >= L) continue;
            float sc = s_stats[r * 3 + 2];
            float* acc = s_acc + r * D + d4 * 4;
            acc[0] *= sc; acc[1] *= sc; acc[2] *= sc; acc[3] *= sc;
            for (int kk = 0; kk < TK8; kk++) {
                float w = s_w[r * TK8 + kk];
                if (w == 0.0f) continue;
                const float* vv = s_v + kk * D + d4 * 4;
                acc[0] += w * vv[0]; acc[1] += w * vv[1];
                acc[2] += w * vv[2]; acc[3] += w * vv[3];
            }
        }
        __syncthreads();
    }

    for (int part = tid; part < TR8 * (D / 4); part += blockDim.x) {
        int r = part / (D / 4);
        int d4 = part % (D / 4);
        int i = row_base + r;
        if (i >= L) continue;
        float inv = 1.0f / s_stats[r * 3 + 1];
        float* acc = s_acc + r * D + d4 * 4;
        float4 o = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
        *((float4*)(output + ((size_t)b * H + h) * L * D + (size_t)i * D) + d4) = o;
    }
}


// v17: chunked-k register-blocked score phase (the shipped design): 64-row
// x 32-key block tiles, 128 score threads own 4x4 sub-tiles, K streamed in
// 16-float smem chunks, PV with 4 threads/row x 32 register accumulators.
#define RRB 64
#define CKB 32
#define KDB 16

__global__ void spa_bench_rb_kernel(const float* Q, const float* K_prefix, const float* V_prefix,
                              const float* K_suffix, const float* V_suffix, float* output,
                              int B, int H, int P, int L, int D) {
    extern __shared__ float dyn[];
    float* s_b = dyn;
    float* s_v = s_b + KDB * CKB;
    float* s_score = s_v + CKB * D;
    float* s_w = s_score + RRB * CKB;
    float* s_stats = s_w + RRB * CKB;

    int bhh = blockIdx.x;
    int row_base = blockIdx.y * RRB;
    if (bhh >= B * H) return;
    int b = bhh / H, h = bhh % H;
    const float* q_b = Q + ((size_t)b * H + h) * L * D;
    const float* ks_b = K_suffix + ((size_t)b * H + h) * L * D;
    const float* vs_b = V_suffix + ((size_t)b * H + h) * L * D;
    const float* kp = K_prefix + (size_t)h * P * D;
    const float* vp = V_prefix + (size_t)h * P * D;
    int tid = threadIdx.x;
    const int pv_r = tid / 4;
    const int pv_g = tid % 4;
    const int my_i = row_base + pv_r;
    float acc[32];
    for (int u = 0; u < 32; u++) acc[u] = 0.f;
    if (tid < RRB) {
        int i = row_base + tid;
        if (i < L) {
            s_stats[tid * 3] = -INFINITY;
            s_stats[tid * 3 + 1] = 0.f;
            s_stats[tid * 3 + 2] = 0.f;
        }
    }
    __syncthreads();
    const int stx = (tid % 128) / 8;
    const int sty = tid % 8;
    const int r0 = stx * 4, c0 = sty * 4;
    float accs[4][4];
    for (int u = 0; u < 4; u++)
        for (int v2 = 0; v2 < 4; v2++) accs[u][v2] = 0.f;
    const int n_d4 = D / 4;

    int total = P + L;
    for (int kt = 0; kt < total; kt += CKB) {
        for (int part = tid; part < CKB * n_d4; part += blockDim.x) {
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
        for (int d0 = 0; d0 < D; d0 += KDB) {
            for (int part = tid; part < KDB * CKB; part += blockDim.x) {
                int dd = part / CKB, kk = part % CKB;
                int j = kt + kk;
                const float* src = (j < P) ? kp + (size_t)j * D
                                           : (j < P + L) ? ks_b + (size_t)(j - P) * D : nullptr;
                s_b[dd * CKB + kk] = (src && d0 + dd < D) ? src[d0 + dd] : 0.f;
            }
            __syncthreads();
            if (tid < 128) {
                for (int dd = 0; dd < KDB; dd++) {
                    float ar[4], br[4];
                    for (int u = 0; u < 4; u++) {
                        int i = row_base + r0 + u;
                        ar[u] = (i < L && d0 + dd < D) ? q_b[(size_t)i * D + d0 + dd] : 0.f;
                    }
                    for (int v2 = 0; v2 < 4; v2++) br[v2] = s_b[dd * CKB + c0 + v2];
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
                    s_score[(r0 + u) * CKB + c0 + v2] =
                        vis ? accs[u][v2] * rsqrtf((float)D) : -INFINITY;
                    accs[u][v2] = 0.f;
                }
        __syncthreads();
        if (tid < RRB) {
            int r = tid, i = row_base + r;
            if (i < L) {
                float m_old = s_stats[r * 3], m2 = m_old;
                for (int kk = 0; kk < CKB; kk++) m2 = fmaxf(m2, s_score[r * CKB + kk]);
                float sc = (m_old == -INFINITY) ? 0.f : expf(m_old - m2);
                float sum2 = s_stats[r * 3 + 1] * sc;
                for (int kk = 0; kk < CKB; kk++) {
                    float w = (s_score[r * CKB + kk] == -INFINITY) ? 0.f
                                                                   : expf(s_score[r * CKB + kk] - m2);
                    s_w[r * CKB + kk] = w;
                    sum2 += w;
                }
                s_stats[r * 3] = m2;
                s_stats[r * 3 + 1] = sum2;
                s_stats[r * 3 + 2] = sc;
            }
        }
        __syncthreads();
        if (my_i < L) {
            float sc = s_stats[pv_r * 3 + 2];
            for (int sl = 0; sl < 8; sl++) {
                int d4 = pv_g * 8 + sl;
                if (d4 >= n_d4) break;
                float* a4 = acc + sl * 4;
                a4[0] *= sc; a4[1] *= sc; a4[2] *= sc; a4[3] *= sc;
                for (int kk = 0; kk < CKB; kk++) {
                    float w = s_w[pv_r * CKB + kk];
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

int main() {
    const int B = 16, H = 32, P = 4096, L = 256, D = 128;
    size_t nq = (size_t)B * H * L * D, np = (size_t)H * P * D;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q(nq), Kp(np), Vp(np), Ks(nq), Vs(nq);
    for (auto& x : Q) x = nd(rng);
    for (auto& x : Kp) x = nd(rng);
    for (auto& x : Vp) x = nd(rng);
    for (auto& x : Ks) x = nd(rng);
    for (auto& x : Vs) x = nd(rng);
    float *dQ, *dKp, *dVp, *dKs, *dVs, *dOut;
    cudaMalloc(&dQ, nq * 4);
    cudaMalloc(&dKp, np * 4);
    cudaMalloc(&dVp, np * 4);
    cudaMalloc(&dKs, nq * 4);
    cudaMalloc(&dVs, nq * 4);
    cudaMalloc(&dOut, nq * 4);
    cudaMemcpy(dQ, Q.data(), nq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dKp, Kp.data(), np * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dVp, Vp.data(), np * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dKs, Ks.data(), nq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dVs, Vs.data(), nq * 4, cudaMemcpyHostToDevice);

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
        printf("%-38s %.4f ms/call\n", name, ms / iters);
    };
    for (int rows : {8, 4, 16}) {
        char name[64];
        snprintf(name, sizeof(name), "v%d warp-per-row (%d rows/block)", rows == 8 ? 1 : (rows == 4 ? 2 : 3), rows);
        dim3 grid(B * H, (L + rows - 1) / rows);
        dim3 block(rows * 32);
        time(name, [&](int) {
            spa_kernel<<<grid, block>>>(dQ, dKp, dVp, dKs, dVs, dOut, B, H, P, L, D);
        });
    }
    {
        dim3 grid(B * H, (L + 8 - 1) / 8);
        dim3 block(8 * 32);
        time("v4 warp-per-row + __ldg (8 rows/block)", [&](int) {
            spa_ldg_kernel<<<grid, block>>>(dQ, dKp, dVp, dKs, dVs, dOut, B, H, P, L, D);
        });
    }
    {
        dim3 grid(B * H, (L + TROWS - 1) / TROWS);
        time("v5 block-tiled flash (32 rows, 16 keys)", [&](int) {
            spa_tiled_kernel<<<grid, 256>>>(dQ, dKp, dVp, dKs, dVs, dOut, B, H, P, L, D);
        });
    }
    {
        size_t smem = (size_t)(TROWSQ + 2 * TKEYSQ + TROWSQ) * D * 4 +
                      (size_t)2 * TROWSQ * TKEYSQ * 4 + (size_t)3 * TROWSQ * 4;
        cudaFuncSetAttribute(spa_tiled_q_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        dim3 grid(B * H, (L + TROWSQ - 1) / TROWSQ);
        time("v6 smem-Q + dyn smem (32 rows, 32 keys)", [&](int) {
            spa_tiled_q_kernel<<<grid, 256, smem>>>(dQ, dKp, dVp, dKs, dVs, dOut, B, H, P, L, D);
        });
    }
    {
        size_t smem = (size_t)(2 * TKEYS7 + TROWS7) * D * 4 +
                      (size_t)2 * TROWS7 * TKEYS7 * 4 + (size_t)3 * TROWS7 * 4;
        cudaFuncSetAttribute(spa_tiled_u_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        dim3 grid(B * H, (L + TROWS7 - 1) / TROWS7);
        time("v7 unroll4 + 64 keys dyn smem", [&](int) {
            spa_tiled_u_kernel<<<grid, 256, smem>>>(dQ, dKp, dVp, dKs, dVs, dOut, B, H, P, L, D);
        });
    }
    {
        size_t smem = (size_t)(TR8 + 2 * TK8 + TR8) * D * 4 +
                      (size_t)2 * TR8 * TK8 * 4 + (size_t)3 * TR8 * 4;
        cudaFuncSetAttribute(spa_v8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        dim3 grid(B * H, (L + TR8 - 1) / TR8);
        time("v8 smem-Q + unroll4 (32 rows, 16 keys)", [&](int) {
            spa_v8_kernel<<<grid, 256, smem>>>(dQ, dKp, dVp, dKs, dVs, dOut, B, H, P, L, D);
        });
    }
    {
        size_t smem = (size_t)CKB * KDB * 4 + (size_t)CKB * D * 4 +
                      (size_t)2 * RRB * CKB * 4 + (size_t)3 * RRB * 4;
        cudaFuncSetAttribute(spa_bench_rb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
        dim3 grid(B * H, (L + RRB - 1) / RRB);
        time("v17 regblock 64x32 (shipped)", [&](int) {
            spa_bench_rb_kernel<<<grid, 256, smem>>>(dQ, dKp, dVp, dKs, dVs, dOut, B, H, P, L, D);
        });
    }
    return 0;
}
