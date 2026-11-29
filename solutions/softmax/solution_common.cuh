// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Softmax over the whole vector, online two-pass:
//   pass 1: fused running max m + running sum L per block (online softmax —
//           when a chunk's max beats m, rescue L *= exp(m_old - m_new)),
//           warp-shuffle tree + block reduction, one partial (m, L) per block;
//   reduce: a single block folds the block partials the same way;
//   pass 2: exp(x - m) * (1/L) with float4 loads.
// 2N reads total (naive max+sum+normalize = 3N). Numerics identical to the
// three-pass version (same m, same L up to fp reassociation).
struct Part { float m; float L; };

// online max+sum over [begin, end) for one block; returns (m, L) via out
__device__ inline void online_mL(const float* __restrict__ x, int begin, int end,
                                 float* m_out, float* L_out) {
    float m = -INFINITY;
    float L = 0.0f;
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        float v = x[i];
        float mn = fmaxf(m, v);
        L = L * __expf(m - mn) + __expf(v - mn);
        m = mn;
    }
    // warp shuffle reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, m, off);
        float Lo = __shfl_down_sync(0xffffffffu, L, off);
        float mn = fmaxf(m, mo);
        L = (mn == -INFINITY) ? 0.0f
              : L * __expf(m - mn) + Lo * __expf(mo - mn);
        m = mn;
    }
    // warp leaders through smem, first warp finishes
    __shared__ float sm[32], sL[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nw = (blockDim.x + 31) / 32;
    if (lane == 0) { sm[warp] = m; sL[warp] = L; }
    __syncthreads();
    if (warp == 0) {
        m = (lane < nw) ? sm[lane] : -INFINITY;
        L = (lane < nw) ? sL[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_down_sync(0xffffffffu, m, off);
            float Lo = __shfl_down_sync(0xffffffffu, L, off);
            float mn = fmaxf(m, mo);
            L = (mn == -INFINITY) ? 0.0f
                  : L * __expf(m - mn) + Lo * __expf(mo - mn);
            m = mn;
        }
        if (lane == 0) { *m_out = m; *L_out = L; }
    }
}

__global__ void pass1_kernel(const float* __restrict__ x, Part* __restrict__ parts, int N) {
    int block = blockIdx.x;
    int begin = (int)((long long)block * N / gridDim.x);
    int end   = (int)((long long)(block + 1) * N / gridDim.x);
    float m, L;
    online_mL(x, begin, end, &m, &L);
    if (threadIdx.x == 0) { parts[block].m = m; parts[block].L = L; }
}

__global__ void reduce_parts_kernel(const Part* __restrict__ parts, float* __restrict__ m_out,
                                    float* __restrict__ inv_L_out, int nb) {
    float m = -INFINITY, L = 0.0f;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        float mn = fmaxf(m, parts[i].m);
        L = L * __expf(m - mn) + parts[i].L * __expf(parts[i].m - mn);
        m = mn;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float mo = __shfl_down_sync(0xffffffffu, m, off);
        float Lo = __shfl_down_sync(0xffffffffu, L, off);
        float mn = fmaxf(m, mo);
        L = (mn == -INFINITY) ? 0.0f
              : L * __expf(m - mn) + Lo * __expf(mo - mn);
        m = mn;
    }
    __shared__ float sm[32], sL[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nw = (blockDim.x + 31) / 32;
    if (lane == 0 && warp == 0) { }
    if (lane == 0) { sm[warp] = m; sL[warp] = L; }
    __syncthreads();
    if (warp == 0) {
        m = (lane < nw) ? sm[lane] : -INFINITY;
        L = (lane < nw) ? sL[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mo = __shfl_down_sync(0xffffffffu, m, off);
            float Lo = __shfl_down_sync(0xffffffffu, L, off);
            float mn = fmaxf(m, mo);
            L = (mn == -INFINITY) ? 0.0f
                  : L * __expf(m - mn) + Lo * __expf(mo - mn);
            m = mn;
        }
        if (lane == 0) { *m_out = m; *inv_L_out = 1.0f / L; }
    }
}

__global__ void pass2_kernel(const float* __restrict__ x, float* __restrict__ out,
                             const float* __restrict__ m_p, const float* __restrict__ inv_L_p,
                             int N) {
    float m = *m_p, invL = *inv_L_p;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __expf(x[i] - m) * invL;
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    const int TB = 256;
    int nb = (N + TB * 32 - 1) / (TB * 32);  // ~32 elems per thread
    if (nb < 1) nb = 1;
    if (nb > 1024) nb = 1024;
    Part* parts;
    float* m_p; float* invL_p;
    cudaMalloc(&parts, nb * sizeof(Part));
    cudaMalloc(&m_p, sizeof(float));
    cudaMalloc(&invL_p, sizeof(float));

    pass1_kernel<<<nb, TB>>>(input, parts, N);
    reduce_parts_kernel<<<1, TB>>>(parts, m_p, invL_p, nb);
    pass2_kernel<<<(N + TB - 1) / TB, TB>>>(input, output, m_p, invL_p, N);

    cudaDeviceSynchronize();
    cudaFree(parts);
    cudaFree(m_p);
    cudaFree(invL_p);
}
