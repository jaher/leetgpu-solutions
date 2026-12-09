// Fused LayerNorm + Linear + erf-GELU (LeetGPU #131, medium): y = gelu(LN(x) W + b),
// x (M,K), W (K,N). Perf shape 4096^3 (68.7 GB traffic if LN were materialized —
// the fusion exists to avoid exactly that: 200 MB total instead of 400+ MB).
//
// Design: two kernels.
//   K1 (stats): one block per row; the row is staged in smem, summed (pass A) and
//      squared-about-the-mean (pass B) — two-pass beats Welford's serial dependence
//      and the smem staging makes both passes coalesced reads of the same 16 KB.
//      Large common offsets are exactly why the variance pass runs on (x - mu), not
//      on x^2 - mu^2. Emits mu[M], rstd[M] (rsqrtf(var + eps)).
//   K2 (GEMM): the proven regblock SGEMM shape (64x64 tile, 4x4 register micro-tile,
//      padded smem) with the LN fold applied while STAGING the A tile:
//        As[k][m] = ((x - mu[row]) * rstd[row]) * gamma[k] + beta[k]
//      mu/rstd vary along m (the smem tile's column index), gamma/beta along k (its
//      row index) — one extra multiply-add per staged element, free against the
//      memory pass. Epilogue: h + bias[n], then exact erf GELU with erff().
// Bounds-checked edges for arbitrary M/K/N.
#include <cuda_runtime.h>

#define BM 64
#define BN 64
#define BK 16
#define RT 4   // register micro-tile edge: 4x4 per thread

// one block per row: two-pass mean/variance over an smem-staged row
// (dynamic smem = K floats, opt-in raised to 48KB for K up to 8192... 8192*4=32KB ok)
__global__ void __launch_bounds__(256)
ln_stats_kernel(const float* __restrict__ x, float* __restrict__ mu_f,
                float* __restrict__ mu_c, float* __restrict__ rstd, int M, int K, float eps) {
    extern __shared__ float s_row[];
    __shared__ double s_sum;
    int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + (size_t)row * K;
    int tid = threadIdx.x;
    // pass A: mean
    double part = 0.0;
    for (int j = tid; j < K; j += blockDim.x) {
        s_row[j] = xr[j];
        part += (double)xr[j];
    }
    // block reduce sum (double smem partials: an fp32 cast here reintroduces the
    // very error the double accumulation is for)
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, (double)part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_sum = t / (double)K;
    }
    __syncthreads();
    double mean = s_sum;
    // pass B: variance about the mean (never x^2 - mu^2: rows carry offsets ~-1000)
    double part2 = 0.0;
    for (int j = tid; j < K; j += blockDim.x) {
        float d = s_row[j] - mean;
        part2 += (double)d * (double)d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part2 += __shfl_xor_sync(0xffffffffu, (double)part2, off);
    if (lane == 0) s_red[warp] = part2;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        double var = t / (double)K;           // biased (divide by K)
        float mf = (float)mean;
        mu_f[row] = mf;
        mu_c[row] = (float)(mean - (double)mf);   // fp64 residual, ~1e-4 magnitude
        rstd[row] = (float)(1.0 / sqrt(var + (double)eps));
    }
}

// GEMM with LN folded into the A-stage, bias + erf-GELU epilogue
__global__ void __launch_bounds__(256)
ln_gemm_gelu_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                    const float* __restrict__ beta, const float* __restrict__ W,
                    const float* __restrict__ bias, float* __restrict__ y,
                    const float* __restrict__ mu_f, const float* __restrict__ mu_c,
                    const float* __restrict__ rstd, int M, int K, int N) {
    __shared__ float As[BK][BM + 1];   // normalized A^T tile: As[k][m]
    __shared__ float Bs[BK][BN + 1];   // B tile: Bs[k][n]

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    float acc[RT][RT];
    #pragma unroll
    for (int i = 0; i < RT; i++)
        #pragma unroll
        for (int j = 0; j < RT; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // stage A^T with the LN fold: As[k][m] = xhat(row0+m, k0+k)
        for (int idx = tid; idx < BM * BK; idx += nth) {
            int m = idx % BM, k = idx / BM;
            int gm = row0 + m, gk = k0 + k;
            float v = 0.0f;
            if (gm < M && gk < K) {
                // split-mu fold, all fp32: (x - mu_f) is exact (Sterbenz-scale
                // cancellation), mu_c restores mu's fp32 rounding error, so xhat
                // carries no row-systematic shift
                float d = (x[(size_t)gm * K + gk] - mu_f[gm]) - mu_c[gm];
                v = d * rstd[gm] * gamma[gk] + beta[gk];
            }
            As[k][m] = v;
        }
        // stage B: Bs[k][n] = W[k0+k][col0+n]
        for (int idx = tid; idx < BN * BK; idx += nth) {
            int n = idx % BN, k = idx / BN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < N && gk < K) ? W[(size_t)gk * N + gn] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float ar[RT], br[RT];
            #pragma unroll
            for (int i = 0; i < RT; i++) ar[i] = As[kk][ty * RT + i];
            #pragma unroll
            for (int j = 0; j < RT; j++) br[j] = Bs[kk][tx * RT + j];
            #pragma unroll
            for (int i = 0; i < RT; i++)
                #pragma unroll
                for (int j = 0; j < RT; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }

    // epilogue: + bias, exact erf GELU
    #pragma unroll
    for (int i = 0; i < RT; i++) {
        int gm = row0 + ty * RT + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < RT; j++) {
            int gn = col0 + tx * RT + j;
            if (gn < N) {
                float h = acc[i][j] + bias[gn];
                y[(size_t)gm * N + gn] = 0.5f * h * (1.0f + erff(h * 0.70710678118654752f));
            }
        }
    }
}

// x, gamma, beta, W, bias, y are device pointers

// Shared stats pass: emits mu (split fp32 hi + fp32 residual) and rstd per
// row. Both the tensor path (solution_sm121.cu) and this CUDA-core path
// consume them. Caller frees all three buffers.
static void ln_run_stats(const float* x, int M, int K, float eps,
                         float** mu_f_p, float** mu_c_p, float** rstd_p) {
    float *mu_f, *mu_c, *rstd;
    cudaMalloc(&mu_f, (size_t)M * 4); cudaMalloc(&mu_c, (size_t)M * 4);
    cudaMalloc(&rstd, (size_t)M * 4);
    cudaFuncSetAttribute(ln_stats_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 48 * 1024);
    ln_stats_kernel<<<M, 256, K * sizeof(float)>>>(x, mu_f, mu_c, rstd, M, K, eps);
    *mu_f_p = mu_f; *mu_c_p = mu_c; *rstd_p = rstd;
}

// CUDA-core solve(): the exact fp32 regblock with the full LN fold in the
// A-stage. Used directly by the sm_90/sm_100 per-arch files and as the
// small/odd-shape fallback by the sm_121 tensor dispatch.
extern "C" void ln_cuda_core_solve(const float* x, const float* gamma, const float* beta,
                                  const float* W, const float* bias, float* y,
                                  int M, int K, int N, float eps) {
    float *mu_f, *mu_c, *rstd;
    ln_run_stats(x, M, K, eps, &mu_f, &mu_c, &rstd);
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    ln_gemm_gelu_kernel<<<grid, block>>>(x, gamma, beta, W, bias, y, mu_f, mu_c, rstd, M, K, N);
    cudaDeviceSynchronize();
    cudaFree(mu_f); cudaFree(mu_c); cudaFree(rstd);
}
