// LayerNorm backward (LeetGPU #144, medium): dx, dgamma, dbeta given the forward
// pass's mean/rstd (unlike RMSNorm-backward, no recompute). Perf shape N=16384,
// C=4096. dx/dgamma/dbeta arrive un-initialized — every element must be written.
//
// Design: same fused shape as rms-norm-backward (#142) with a second partial:
//   - fused kernel, one block per 16 rows: per row, two global reduction passes
//     (m1 = mean(g) with g = dy*gamma, m2 = mean(g*xhat)), then dx written and
//     dy*xhat / dy accumulated into per-block smem partials for dgamma/dbeta
//     (2*C floats smem — gated: C <= 12288 fits the 96 KB opt-in cap; larger C
//     falls back to a dbeta-only streaming reduce over dy).
//   - partial reduce kernel: column reduction of [num_blocks][C] partials into
//     dgamma and dbeta (or dbeta from dy directly in the large-C fallback).
#include <cuda_runtime.h>

#define LB 128  // rows per block

__device__ __forceinline__ double shfl_xor_d(double v, int off) {
    int lo = __double2loint(v), hi = __double2hiint(v);
    lo = __shfl_xor_sync(0xffffffffu, lo, off);
    hi = __shfl_xor_sync(0xffffffffu, hi, off);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double block_sum_d(double v, double* s_red, int tid, int nth) {
    int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += shfl_xor_d(v, off);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    double t = 0.0;
    if (warp == 0) {
        t = (lane < (nth + 31) / 32) ? s_red[lane] : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += shfl_xor_d(t, off);
    }
    return t;
}

// fused: dx + dgamma/dbeta partials in double smem (LB rows per block; 2*C doubles)
__global__ void __launch_bounds__(256)
ln_bwd_fused_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                    const float* __restrict__ mean, const float* __restrict__ rstd,
                    const float* __restrict__ dy, float* __restrict__ dx,
                    double* __restrict__ dg_partial, double* __restrict__ db_partial,
                    int N, int C) {
    extern __shared__ double smem[];
    double* s_dg = smem;
    double* s_db = smem + C;
    __shared__ double s_red[32];
    __shared__ double s_mm[2];
    int tid = threadIdx.x, nth = blockDim.x;
    int row0 = blockIdx.x * LB;
    int row_end = min(row0 + LB, N);
    for (int j = tid; j < C; j += nth) { s_dg[j] = 0.0; s_db[j] = 0.0; }
    __syncthreads();
    for (int i = row0; i < row_end; i++) {
        const float* xr = x + (size_t)i * C;
        const float* dyr = dy + (size_t)i * C;
        float* dxr = dx + (size_t)i * C;
        float mu = mean[i], r = rstd[i];
        double p1 = 0.0, p2 = 0.0;
        for (int j = tid; j < C; j += nth) {
            float xhat = (xr[j] - mu) * r;
            float g = dyr[j] * gamma[j];
            p1 += (double)g;
            p2 += (double)g * (double)xhat;
        }
        p1 = block_sum_d(p1, s_red, tid, nth);
        if (tid == 0) s_mm[0] = p1;
        __syncthreads();
        p2 = block_sum_d(p2, s_red, tid, nth);
        if (tid == 0) s_mm[1] = p2;
        __syncthreads();
        double m1 = s_mm[0] / (double)C;
        double m2 = s_mm[1] / (double)C;
        for (int j = tid; j < C; j += nth) {
            float xhat = (xr[j] - mu) * r;
            float g = dyr[j] * gamma[j];
            dxr[j] = (float)(r * ((double)g - m1 - (double)xhat * m2));
            s_dg[j] += (double)dyr[j] * (double)xhat;
            s_db[j] += (double)dyr[j];
        }
        __syncthreads();
    }
    double* dg = dg_partial + (size_t)blockIdx.x * C;
    double* db = db_partial + (size_t)blockIdx.x * C;
    for (int j = tid; j < C; j += nth) { dg[j] = s_dg[j]; db[j] = s_db[j]; }
}

// huge-C fallback: no smem partials at all; dgamma/dbeta via global atomics onto a
// zeroed buffer (only reached when C*8 exceeds the 96KB smem cap — correctness path)
__global__ void __launch_bounds__(256)
ln_bwd_hugeC_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                    const float* __restrict__ mean, const float* __restrict__ rstd,
                    const float* __restrict__ dy, float* __restrict__ dx,
                    float* __restrict__ dgamma, float* __restrict__ dbeta,
                    int N, int C) {
    __shared__ double s_red[32];
    __shared__ double s_mm[2];
    int tid = threadIdx.x, nth = blockDim.x;
    for (int i = blockIdx.x; i < N; i += gridDim.x) {
        const float* xr = x + (size_t)i * C;
        const float* dyr = dy + (size_t)i * C;
        float* dxr = dx + (size_t)i * C;
        float mu = mean[i], r = rstd[i];
        double p1 = 0.0, p2 = 0.0;
        for (int j = tid; j < C; j += nth) {
            float xhat = (xr[j] - mu) * r;
            float g = dyr[j] * gamma[j];
            p1 += (double)g;
            p2 += (double)g * (double)xhat;
        }
        p1 = block_sum_d(p1, s_red, tid, nth);
        if (tid == 0) s_mm[0] = p1;
        __syncthreads();
        p2 = block_sum_d(p2, s_red, tid, nth);
        if (tid == 0) s_mm[1] = p2;
        __syncthreads();
        double m1 = s_mm[0] / (double)C;
        double m2 = s_mm[1] / (double)C;
        for (int j = tid; j < C; j += nth) {
            float xhat = (xr[j] - mu) * r;
            float g = dyr[j] * gamma[j];
            dxr[j] = (float)(r * ((double)g - m1 - (double)xhat * m2));
            atomicAdd(&dgamma[j], (float)((double)dyr[j] * (double)xhat));
            atomicAdd(&dbeta[j], dyr[j]);
        }
        __syncthreads();
    }
}

// column reduce: dgamma (+ dbeta when both partials exist)
__global__ void __launch_bounds__(256)
ln_dw_reduce_kernel(const double* __restrict__ dg_partial, const double* __restrict__ db_partial,
                    float* __restrict__ dgamma, float* __restrict__ dbeta,
                    int num_blocks, int C, int have_db) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= C) return;
    double a = 0.0, b = 0.0;
    for (int blk = 0; blk < num_blocks; blk++) {
        a += (double)dg_partial[(size_t)blk * C + j];
        if (have_db) b += (double)db_partial[(size_t)blk * C + j];
    }
    dgamma[j] = (float)a;
    if (have_db) dbeta[j] = (float)b;
}

// dbeta fallback: stream dy, thread per column
__global__ void __launch_bounds__(256)
ln_dbeta_kernel(const float* __restrict__ dy, float* __restrict__ dbeta, int N, int C) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= C) return;
    float acc = 0.0f;
    for (int i = 0; i < N; i++) acc += dy[(size_t)i * C + j];
    dbeta[j] = acc;
}

// x, gamma, mean, rstd, dy, dx, dgamma, dbeta are device pointers
extern "C" void solve(const float* x, const float* gamma, const float* mean, const float* rstd,
                      const float* dy, float* dx, float* dgamma, float* dbeta, int N, int C) {
    int num_blocks = (N + LB - 1) / LB;
    int threads = 256;
    // partials cached across calls (workspace-caching pattern; the two
    // per-call cudaMalloc/Free pairs of 16 MB buffers synchronize and
    // dominated at the perf shape)
    static double* dg_partial = nullptr;
    static double* db_partial_s = nullptr;
    static size_t p_cap = 0;
    size_t p_need = (size_t)num_blocks * C * 8;
    if (p_cap < p_need) {
        if (dg_partial) cudaFree(dg_partial);
        if (db_partial_s) cudaFree(db_partial_s);
        cudaMalloc(&dg_partial, p_need);
        cudaMalloc(&db_partial_s, p_need);
        p_cap = p_need;
    }
    if ((size_t)2 * C * 8 <= 96 * 1024) {
        // perf path: double smem partials for dgamma + dbeta
        double* db_partial = db_partial_s;
        cudaFuncSetAttribute(ln_bwd_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        ln_bwd_fused_kernel<<<num_blocks, threads, (size_t)2 * C * 8>>>(
            x, gamma, mean, rstd, dy, dx, dg_partial, db_partial, N, C);
        ln_dw_reduce_kernel<<<(C + threads - 1) / threads, threads>>>(
            dg_partial, db_partial, dgamma, dbeta, num_blocks, C, 1);
    } else {
        // huge-C correctness path: no smem partials, global atomics
        cudaMemsetAsync(dgamma, 0, (size_t)C * 4);
        cudaMemsetAsync(dbeta, 0, (size_t)C * 4);
        int grid = num_blocks < 1024 ? num_blocks : 1024;
        ln_bwd_hugeC_kernel<<<grid, threads>>>(x, gamma, mean, rstd, dy, dx, dgamma, dbeta, N, C);
    }
    cudaDeviceSynchronize();
}
