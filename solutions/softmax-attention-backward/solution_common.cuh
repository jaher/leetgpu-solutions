// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>
#include <vector>

// Softmax Attention Backward (LeetGPU #111): given the forward
// S = Q·K^T/sqrt(d), P = softmax(S) over keys (dim=1), compute
//   dV = P^T · dO
//   dS = (dP⊙P − P·rowsum(dP⊙P)) / sqrt(d),  dP = dO · V^T
//   dQ = dS · K
//   dK = dS^T · Q
// Q/dO (M,d), K/V (N,d). fp32, tol 1e-4. Perf: M=8192, N=4096, d=128.
//
// Design: softmax kernel (online, per query row) materializes P (M×N);
// dP materialized by a GEMM; dS elementwise with a per-row sum; the four
// contractions run through one register-blocked GEMM kernel
// (64×64 tiles, 4×4/thread, k-chunked smem staging) with transA/transB
// flags covering the transposed accesses (P^T, V^T, dS^T).
#define TILE 64
#define RB 4
#define KD 16

// generic regblock GEMM: C[M,N] = op(A)·op(B), op = identity or transpose
__global__ void gemm_kernel(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int M, int N, int K, int transA, int transB) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row0 = blockIdx.x * TILE + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;
    // A op: a(i,k) = transA ? A[k*M + i] : A[i*K + k]
    // B op: b(k,j) = transB ? B[j*K + k] : B[k*N + j]
    float acc[RB][RB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;
    int num_k = (K + TILE - 1) / TILE;
    // M02: float4 global loads for the non-transposed sides (row-major,
    // 16B-aligned when K%4==0 / N%4==0); transposed sides stay scalar.
    const bool avec = !transA && ((K & 3) == 0);
    const bool bvec = !transB && ((N & 3) == 0);
    for (int t = 0; t < num_k; t++) {
        int kbase = t * TILE;
        if (avec) {
            const float4* a4 = (const float4*)A;
            for (int idx = threadIdx.x; idx < RB * (TILE / 4); idx += (TILE / RB)) {
                int i = idx / (TILE / 4), c4 = idx % (TILE / 4);
                int r = row0 + i, c = kbase + c4 * 4;
                bool in = (r < M) && (c + 4 <= K);
                float4 v = in ? a4[(size_t)r * (K / 4) + (c / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                As[ty * RB + i][c4 * 4 + 0] = v.x;
                As[ty * RB + i][c4 * 4 + 1] = v.y;
                As[ty * RB + i][c4 * 4 + 2] = v.z;
                As[ty * RB + i][c4 * 4 + 3] = v.w;
            }
        } else {
        for (int i = 0; i < RB; i++) {
            int r = row0 + i;
            for (int j = 0; j < RB; j++) {
                int c = kbase + tx * RB + j;
                float av = 0.0f;
                if (r < M && c < K) av = transA ? A[(size_t)c * M + r] : A[(size_t)r * K + c];
                As[ty * RB + i][tx * RB + j] = av;
            }
        }
        }
        if (bvec) {
            const float4* b4 = (const float4*)B;
            // B tile spans all TILE k-rows: i over TILE, split across all
            // (ty, tx) threads.
            for (int idx = threadIdx.x + threadIdx.y * (TILE / RB);
                 idx < TILE * (TILE / 4); idx += (TILE / RB) * (TILE / RB)) {
                int i = idx / (TILE / 4), c4 = idx % (TILE / 4);
                int r2 = kbase + i, c2 = blockIdx.y * TILE + c4 * 4;  // block-level base
                bool in = (r2 < K) && (c2 + 4 <= N);
                float4 v = in ? b4[(size_t)r2 * (N / 4) + (c2 / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                Bs[i][c4 * 4 + 0] = v.x;
                Bs[i][c4 * 4 + 1] = v.y;
                Bs[i][c4 * 4 + 2] = v.z;
                Bs[i][c4 * 4 + 3] = v.w;
            }
        } else {
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                float bv = 0.0f;
                if (r2 < K && c2 < N) bv = transB ? B[(size_t)c2 * K + r2] : B[(size_t)r2 * N + c2];
                Bs[ty * RB + i][tx * RB + j] = bv;
            }
        }
        }
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++) {
            float ar[RB], br[RB];
            for (int i = 0; i < RB; i++) ar[i] = As[ty * RB + i][kk];
            for (int j = 0; j < RB; j++) br[j] = Bs[kk][tx * RB + j];
            for (int i = 0; i < RB; i++)
                for (int j = 0; j < RB; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < RB; i++) {
        int r = row0 + i;
        if (r >= M) continue;
        for (int j = 0; j < RB; j++) {
            int c = col0 + j;
            if (c < N) C[(size_t)r * N + c] = acc[i][j];
        }
    }
}

// ---- split-K variant of the same GEMM ----
// The two TRANSPOSED contractions (dV = P^T·dO and dK = dS^T·Q) are
// (N,d,M) = (4096,128,8192), which at a 64x64 output tile is 64 x 2 = 128
// blocks = 2.67 waves on 48 SMs. Measured alone they take 1.4730 / 1.4679 ms
// for the same 8.59 GFLOP that the 170-wave QK^T and dP gemms do in 1.0753 /
// 1.0781 ms — 1.37x slower for identical work, because the third wave runs 32
// of 48 SMs. dQ at (M,d,N) = 256 blocks = 5.33 waves already runs at full rate,
// so it is specifically the 2.67-wave shapes that suffer.
//
// Splitting the K reduction across SK blocks turns 128 blocks into 128*SK.
// Measured on the dV shape (partials + reduce included):
//   SK=1  128 blocks   2.67 waves  1.4650 ms
//   SK=2  256 blocks   5.33 waves  1.5302 ms  (+4.5%)
//   SK=4  512 blocks  10.67 waves  1.4073 ms  (-3.9%)
//   SK=8 1024 blocks  21.33 waves  1.1934 ms  (-18.5%)  <- optimum
//   SK=16 2048 blocks 42.67 waves  1.2657 ms  (-13.6%)
//   SK=32 4096 blocks 85.33 waves  1.5222 ms  (+3.9%)
// SK=16 and beyond lose because the reduce kernel's partial traffic grows
// linearly while the gemm's wave efficiency is already saturated.
#define SAB_SK 8

__global__ void __launch_bounds__(256)
gemm_splitk_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ P, int M, int N, int K, int transA, int transB, int SK) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row0 = blockIdx.x * TILE + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;
    int kchunk = (K + SK - 1) / SK;
    int k0 = blockIdx.z * kchunk;
    int k1 = min(k0 + kchunk, K);
    float acc[RB][RB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;
    // LOAD-BEARING: the staging guards are (c < k1) and (r2 < k1), NOT
    // (c < K) / (r2 < K). The staging loop walks the full TILE=64 width and
    // only checks the bound, so a (c < K) guard lets a block whose chunk ends
    // at k1 < K stage the WHOLE remaining K range — every non-empty block then
    // computes the full product and the reduce sums SK copies of it. That is
    // how the first attempt failed: SK=2 measured 2.0x the SK=1 result on most
    // elements (1.996, 2.022, 2.186, 1.980, ...) instead of 1.0x.
    for (int kb = k0; kb < k1; kb += TILE) {
        for (int i = 0; i < RB; i++) {
            int r = row0 + i;
            for (int j = 0; j < RB; j++) {
                int c = kb + tx * RB + j;
                float av = 0.0f;
                if (r < M && c < k1) av = transA ? A[(size_t)c * M + r] : A[(size_t)r * K + c];
                As[ty * RB + i][tx * RB + j] = av;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kb + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                float bv = 0.0f;
                if (r2 < k1 && c2 < N) bv = transB ? B[(size_t)c2 * K + r2] : B[(size_t)r2 * N + c2];
                Bs[ty * RB + i][tx * RB + j] = bv;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++) {
            float ar[RB], br[RB];
            for (int i = 0; i < RB; i++) ar[i] = As[ty * RB + i][kk];
            for (int j = 0; j < RB; j++) br[j] = Bs[kk][tx * RB + j];
            for (int i = 0; i < RB; i++)
                for (int j = 0; j < RB; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    // LOAD-BEARING: this block must write its tile EVEN WHEN its k-range is
    // empty. With K < SAB_SK*kchunk the trailing z blocks get k0 >= K and skip
    // the loop above, leaving acc at zero — but if the store were guarded by
    // (k1 > k0) those blocks would write nothing and sab_reduce_kernel would
    // sum whatever the previous call left in that partial slot. That is exactly
    // how the M=2 N=3 d=4 spec case failed: K=M=2, kchunk=1, so z=2..7 are
    // empty and the reduce read stale memory (err/tol = 3540).
    float* out = P + (size_t)blockIdx.z * M * N;
    for (int i = 0; i < RB; i++) {
        int r = row0 + i;
        if (r >= M) continue;
        for (int j = 0; j < RB; j++) {
            int c = col0 + j;
            if (c < N) out[(size_t)r * N + c] = acc[i][j];
        }
    }
}

__global__ void __launch_bounds__(256)
sab_reduce_kernel(const float* __restrict__ P, float* __restrict__ C, long long MN, int SK) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float s = 0.0f;
    for (int k = 0; k < SK; k++) s += P[(size_t)k * MN + i];
    C[i] = s;
}

// P = softmax(Q*K^T/sqrt(d)) over keys, materialized in two steps:
// a regblock GEMM writes the scaled scores S (M*N), then a rowwise
// in-place softmax (block per row, coalesced strided max/exp/normalize —
// the min-p skeleton without the mask).
__global__ void scale_softmax_kernel(float* __restrict__ S, int M, int N, float inv_scale) {
    int i = blockIdx.x;
    float* row = S + (size_t)i * N;
    int tid = threadIdx.x;
    float m = -INFINITY;
    for (int j = tid; j < N; j += blockDim.x) m = fmaxf(m, row[j] * inv_scale);
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    __shared__ float ws[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) ws[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mm = -INFINITY;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) mm = fmaxf(mm, ws[w]);
        ws[0] = mm;
    }
    __syncthreads();
    m = ws[0];
    float sum = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) {
        float e = expf(row[j] * inv_scale - m);
        row[j] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) ws[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) s += ws[w];
        ws[0] = s;
    }
    __syncthreads();
    float inv = 1.0f / ws[0];
    for (int j = tid; j < N; j += blockDim.x) row[j] *= inv;
}

// dS = (dP⊙P − P·rowsum(dP⊙P)) / sqrt(d)
__global__ void ds_kernel(const float* __restrict__ dP, const float* __restrict__ P,
                          float* __restrict__ dS, int M, int N, float inv_scale) {
    int i = blockIdx.x;  // one block per query row
    int tid = threadIdx.x;
    const float* dp = dP + (size_t)i * N;
    const float* p = P + (size_t)i * N;
    float part = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) part += dp[j] * p[j];
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    __shared__ float ws[32];
    int warp = tid / 32, lane = tid & 31;
    if (lane == 0) ws[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) s += ws[w];
        ws[0] = s;
    }
    __syncthreads();
    float rowsum = ws[0];
    float* ds = dS + (size_t)i * N;
    for (int j = tid; j < N; j += blockDim.x) ds[j] = (dp[j] * p[j] - p[j] * rowsum) * inv_scale;
}

static void launch_gemm(const float* A, const float* B, float* C, int M, int N, int K, int tA,
                        int tB) {
    dim3 grid((M + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    dim3 block(TILE / RB, TILE / RB);
    gemm_kernel<<<grid, block>>>(A, B, C, M, N, K, tA, tB);
}

// Split-K form: the K reduction is spread over SAB_SK blocks (grid.z) writing
// to `part`, then reduced into C. Only worth it when the plain grid is a small
// number of waves — see the measurement table above gemm_splitk_kernel.
static void launch_gemm_sk(const float* A, const float* B, float* part, float* C, int M, int N,
                           int K, int tA, int tB) {
    dim3 grid((M + TILE - 1) / TILE, (N + TILE - 1) / TILE, SAB_SK);
    dim3 block(TILE / RB, TILE / RB);
    gemm_splitk_kernel<<<grid, block>>>(A, B, part, M, N, K, tA, tB, SAB_SK);
    long long mn = (long long)M * N;
    sab_reduce_kernel<<<(unsigned)((mn + 255) / 256), 256>>>(part, C, mn, SAB_SK);
}

// Q, K, V, dO, dQ, dK, dV are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ,
                      float* dK, float* dVout, int M, int N, int d) {
    float inv_scale = 1.0f / sqrtf((float)d);
    size_t nMN = (size_t)M * N;
    // M x N score buffers cached across calls (workspace-caching pattern;
    // three per-call cudaMalloc/Free pairs of 134 MB each synchronize and
    // were a large fraction of total)
    static float* dP_buf = nullptr;
    static float* dDP = nullptr;
    static float* dDS = nullptr;
    static float* dPart = nullptr;   // split-K partials for the two transposed gemms
    static size_t cap = 0;
    size_t need = nMN * sizeof(float);
    // The split-K partials are SAB_SK x (N*d) floats — 8 x 4096 x 128 x 4 =
    // 16.8 MB at the perf shape, against the 134.2 MB score buffers already
    // cached here.
    size_t pneed = (size_t)SAB_SK * N * d * sizeof(float);
    if (cap < need || !dPart) {
        if (dP_buf) cudaFree(dP_buf);
        if (dDP) cudaFree(dDP);
        if (dDS) cudaFree(dDS);
        if (dPart) cudaFree(dPart);
        cudaMalloc(&dP_buf, need);
        cudaMalloc(&dDP, need);
        cudaMalloc(&dDS, need);
        cudaMalloc(&dPart, pneed);
        cap = need;
    }

    // P = softmax(Q·K^T/sqrt(d)): GEMM into the buffer, then in-place
    // rowwise softmax
    launch_gemm(Q, K, dP_buf, M, N, d, 0, 1);
    {
        // fold the 1/sqrt(d) scale into the softmax pass via a small
        // wrapper kernel is overkill — scale S in the same pass by
        // launching a dedicated kernel would cost another read; instead
        // scale inside rowwise_softmax via an extra arg
    }
    scale_softmax_kernel<<<M, 256>>>(dP_buf, M, N, inv_scale);
    // dV = P^T · dO   → (N,M)·(M,d). Split-K: 128 blocks is 2.67 waves and the
    // third wave runs 32 of 48 SMs, which costs 1.37x on identical FLOPs.
    launch_gemm_sk(dP_buf, dO, dPart, dVout, N, d, M, 1, 0);
    // dP = dO · V^T   → (M,d)·(d,N)
    launch_gemm(dO, V, dDP, M, N, d, 0, 1);
    // dS = (dP⊙P − P·rowsum(dP⊙P)) / sqrt(d)
    ds_kernel<<<M, 256>>>(dDP, dP_buf, dDS, M, N, inv_scale);
    // dQ = dS · K     → (M,N)·(N,d). 256 blocks = 5.33 waves already runs at
    // full rate, so this one is NOT split.
    launch_gemm(dDS, K, dQ, M, d, N, 0, 0);
    // dK = dS^T · Q   → (N,M)·(M,d). Same 2.67-wave shape as dV.
    launch_gemm_sk(dDS, Q, dPart, dK, N, d, M, 1, 0);
    cudaDeviceSynchronize();
}
