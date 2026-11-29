// Multi-scale deformable attention (LeetGPU #123, hard): Deformable-DETR core.
// Per (query, head, level, point): un-normalize (loc_x, loc_y) into the level's
// pixel grid (x = loc_x·W − 0.5, half-pixel convention), bilinear-sample the
// level's feature row with zero padding outside, weight by attn_weight (as
// given), accumulate over levels × points. value is (total_spatial, H, d) with
// level l's rows at the exclusive prefix sum of H_l·W_l.
//
// Design: one WARP per (query, head). The warp's L·P ≤ 64 sampling locations
// are enumerated lane-parallel: lane handles (l, p) pairs round-robin; each
// computes the bilinear corner weights and gathers d-wide vectors... d ≤ 64 >
// 32 lanes: the corner gather is per (corner, feature) — a warp per (q, h)
// with lane-partitioned FEATURES per (l, p) serially is the simpler shape:
// for each (l, p): compute (x0, y0, dx, dy) on lane 0, broadcast via shfl; all
// 4 corners: each corner's feature vector is accumulated lane-strided
// (c = lane + j·32). value reads: value[(start + r·W + c_pixel)·H + h)·d + c]
// — for fixed (l, p, corner), the lane-strided c read is contiguous ✓.
// Grid: (num_queries, num_heads) blocks of 32 threads. Q·H = 21760·8 = 174K
// warps at the perf shape ✓ plenty.
#include <cuda_runtime.h>

__global__ void __launch_bounds__(32)
mda_kernel(const float* __restrict__ value, const int* __restrict__ shapes,
           const float* __restrict__ loc, const float* __restrict__ aw,
           float* __restrict__ out, int Q, int H, int d, int L, int P) {
    const int lane = threadIdx.x & 31;
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    // level starts (L ≤ 8 — compute in registers on all lanes)
    int start[8], lw[8], lh[8];
    int acc0 = 0;
    for (int l = 0; l < L; l++) {
        lh[l] = shapes[2 * l];
        lw[l] = shapes[2 * l + 1];
        start[l] = acc0;
        acc0 += lh[l] * lw[l];
    }
    float acc[2];                          // d ≤ 64 → features c = lane, lane+32
    #pragma unroll
    for (int j = 0; j < 2; j++) acc[j] = 0.f;
    const float* locq = loc + (((size_t)q * H + h) * L * P) * 2;
    const float* awq = aw + ((size_t)q * H + h) * L * P;
    for (int l = 0; l < L; l++) {
        const int wl = lw[l], hl = lh[l];
        const size_t lev0 = (size_t)start[l] * H + h;   // + row*W*H + col*H ... layout:
        // value[(start + r*W + c_pix) * H + h) * d + c] = ((size_t)(start + r*W + c_pix)*H + h)*d + c
        for (int p = 0; p < P; p++) {
            float lx = locq[(l * P + p) * 2 + 0];
            float ly = locq[(l * P + p) * 2 + 1];
            float x = lx * wl - 0.5f;
            float y = ly * hl - 0.5f;
            float xf = floorf(x), yf = floorf(y);
            float dx = x - xf, dy = y - yf;
            int x0 = (int)xf, y0 = (int)yf;
            float wgt = awq[l * P + p];
            #pragma unroll
            for (int corner = 0; corner < 4; corner++) {
                int i = corner >> 1, j2 = corner & 1;   // i = row offset, j2 = col offset
                int rr = y0 + i, cc = x0 + j2;
                float wcr = (i ? dy : 1.f - dy) * (j2 ? dx : 1.f - dx);
                bool inside = (rr >= 0 && rr < hl && cc >= 0 && cc < wl);
                if (!inside) continue;
                const float* base = value + (((size_t)(start[l] + (size_t)rr * wl + cc) * H + h)) * d;
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    int c = j * 32 + lane;
                    if (c < d) acc[j] += wgt * wcr * base[c];
                }
            }
        }
    }
    float* o = out + ((size_t)q * H + h) * d;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int c = j * 32 + lane;
        if (c < d) o[c] = acc[j];
    }
}

// value, spatial_shapes, sampling_loc, attn_weight, output are device pointers
extern "C" void solve(const float* value, const int* spatial_shapes, const float* sampling_loc,
                      const float* attn_weight, float* output, int num_queries, int num_heads,
                      int head_dim, int num_levels, int num_points) {
    dim3 grid(num_queries, num_heads);
    mda_kernel<<<grid, 32>>>(value, spatial_shapes, sampling_loc, attn_weight, output,
                             num_queries, num_heads, head_dim, num_levels, num_points);
    cudaDeviceSynchronize();
}
