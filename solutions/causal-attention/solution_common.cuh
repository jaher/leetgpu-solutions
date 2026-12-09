// Arch-neutral implementation for causal-attention (LeetGPU #53, hard):
// the row LSE kernel, the PV regblock, and the host dispatch live here —
// genuinely identical across sm_90/sm_100/sm_121 (plain fp32 CUDA-core
// code, no tensor-core or async-path techniques). The arch-specific
// tensor-core QK kernel (tf32 WMMA and its per-arch carrier notes) lives
// in solution_sm90.cu / solution_sm100.cu / solution_sm121.cu, which each
// define ca_qk_launch() and then include this header.
#include <cuda_runtime.h>
#include <math_constants.h>

// ---------------- regblock GEMM shape constants (PV kernel) ----------------
#define GB 64
#define GN 64
#define GK 16
#define GR 4

// arch-provided: the per-arch QK tensor-core launcher (solution_sm*.cu)
void ca_qk_launch(const float* Q, const float* K, float* S, int M, int d, float scale);

__attribute__((noinline)) double refcell(const float* Q, const float* K,
                                         const float* hS, int d, float scale,
                                         int M, int m, int n) {
    double a=0;
    for(int c=0;c<d;c++) a+=(double)Q[(size_t)m*d+c]*K[(size_t)n*d+c];
    a*=scale;
    double diff=a-(double)hS[(size_t)m*M+n];
    return diff<0?-diff:diff;
}

// Row log-sum-exp over the causal prefix: lse[m] = max_j s + log(sum exp(s-max)).
// The softmax full pass is FUSED AWAY: PV applies exp(s - lse[m]) on the fly
// while staging its A tiles (the weights are exactly the normalized softmax —
// exp(s - mx - log L) — so the M×M read+write softmax pass, ~150 MB at
// M=5000, disappears; only one 50 MB prefix read remains).
__global__ void __launch_bounds__(256)
ca_lse_kernel(const float* __restrict__ S, float* __restrict__ lse, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = S + (size_t)m * M;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j <= m; j += blockDim.x) mx = fmaxf(mx, row[j]);
    __shared__ float s_red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = -INFINITY;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t = fmaxf(t, s_red[w]);
        s_red[0] = t;
    }
    __syncthreads();
    mx = s_red[0];
    float L = 0.0f;
    for (int j = threadIdx.x; j <= m; j += blockDim.x)
        L += __expf(row[j] - mx);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) L += __shfl_xor_sync(0xffffffffu, L, off);
    if (lane == 0) s_red[warp] = L;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        lse[m] = mx + __logf(t);
    }
}

// O = P·V where P[m][k] = exp(S[m][k] - lse[m]) — the softmax applied on the
// fly during A-staging (kernel fusion: the standalone softmax pass is gone).
// S holds raw tf32 scores; future keys are -INFINITY so exp gives exactly 0
// (weight zero — V rows there must not contribute). The A-side staging reads
// S[m*M+k] k-major (stride M per m) — uncoalesced but L2-absorbed; a transpose
// pass measured SLOWER (12.9ms vs 8.0ms) and was rejected.
__global__ void __launch_bounds__(256)
ca_pv_kernel(const float* __restrict__ S, const float* __restrict__ lse,
             const float* __restrict__ V,
             float* __restrict__ O, int M, int d) {
    __shared__ float As[GK][GB + 1];
    __shared__ float Bs[GK][GN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = tx + ty * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * GB;
    const int col0 = blockIdx.x * GN;
    float acc[GR][GR];
    #pragma unroll
    for (int i = 0; i < GR; i++)
        #pragma unroll
        for (int j = 0; j < GR; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < M; k0 += GK) {
        for (int idx = tid; idx < GB * GK; idx += nth) {
            int m = idx / GK, k = idx % GK;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < M)
                ? __expf(S[(size_t)gm * M + gk] - lse[gm]) : 0.0f;
        }
        for (int idx = tid; idx < GN * GK; idx += nth) {
            int n = idx % GN, k = idx / GN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < d && gk < M) ? V[(size_t)gk * d + gn] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < GK; kk++) {
            float ar[GR], br[GR];
            #pragma unroll
            for (int i = 0; i < GR; i++) ar[i] = As[kk][ty * GR + i];
            #pragma unroll
            for (int j = 0; j < GR; j++) br[j] = Bs[kk][tx * GR + j];
            #pragma unroll
            for (int i = 0; i < GR; i++)
                #pragma unroll
                for (int j = 0; j < GR; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < GR; i++) {
        int gm = row0 + ty * GR + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < GR; j++) {
            int gn = col0 + tx * GR + j;
            if (gn < d) O[(size_t)gm * d + gn] = acc[i][j];
        }
    }
}

// Q, K, V, output are device pointers (M x d each).
// Round 21: this materialized-score pipeline is now the CUDA-core FALLBACK
// (ca_cuda_core_solve); the sm_121 file dispatches d==128 to a fused 3xTF32
// mma tensor flash (solution_sm121.cu) and everything else comes here.
void ca_cuda_core_solve(const float* Q, const float* K, const float* V,
                        float* output, int M, int d) {
    // Materialized-score pipeline: S = Q-K^T (causal -inf, tf32 WMMA), row
    // log-sum-exp, O = P·V with P = exp(S - lse) applied inside PV's staging
    // (softmax fused away as a full pass). At M=5000 the S matrix is 100 MB
    // (fits DRAM easily); this beats the smem-staged flash kernel for
    // SINGLE-HEAD attention, where flash's per-row prefix re-staging has
    // nothing to amortize against (multi-head problems 93, 74 and 26 share
    // K/V across heads -- there flash wins).
    float scale = 1.0f / sqrtf((float)d);
    // Workspaces are cached across calls (the 2d-fft lesson: per-call
    // cudaMalloc/Free of the 100 MB score matrix costs more than the kernels)
    static float* S = nullptr;
    static float* lse = nullptr;
    static size_t S_cap = 0;
    size_t need = (size_t)M * M * 4;
    if (S_cap < need) {
        if (S) cudaFree(S);
        if (lse) cudaFree(lse);
        cudaMalloc(&S, need);
        cudaMalloc(&lse, (size_t)M * 4);
        S_cap = need;
    }
    // arch-specific QK launch (per-arch file defines ca_qk_launch — the
    // tf32 WMMA kernel is hard-wired for 4 warps: 128 threads)
    ca_qk_launch(Q, K, S, M, d, scale);
    ca_lse_kernel<<<M, 256>>>(S, lse, M);
    // PV's N-dim is d (not M) — separate grid; softmax fused into its staging
    dim3 pvgrid((d + GN - 1) / GN, (M + GB - 1) / GB);
    ca_pv_kernel<<<pvgrid, dim3(16, 16)>>>(S, lse, V, output, M, d);
    cudaDeviceSynchronize();
}
