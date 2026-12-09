// Multi-LoRA batched linear (LeetGPU #133, medium): y = xW + scale*(x A_a) B_a per
// token (a = adapter_ids[t]; a = -1 → base only). Perf shape T=1024, K=N=4096,
// R=16, L=8 — the base GEMM (34.4 GFLOP) dominates; the LoRA path is O(T*K*R + T*R*N).
//
// Design: three kernels.
//   1. base: the regblock SGEMM writes y = xW (every token, every output tile).
//   2. lora1: one thread per (token, r): z[t][r] = Σ_k x[t][k]·A[a_t][k][r]; tokens
//      with a_t = -1 skip (z stays zero).
//   3. lora2: one thread per (token, n-tile of 4): y[t][n] += scale·Σ_r z[t][r]·
//      B[a_t][r][n] — reads y back, adds, writes (y is fully written by the base
//      GEMM first, so the read-modify-write is safe after it).
#include <cuda_runtime.h>

#define BM 64
#define BN 64
#define BK 16
#define RT 4

__global__ void __launch_bounds__(256)
mm_regblock_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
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
    // M02: float4 global loads + k-fast per thread (consecutive lanes read
    // consecutive floats; the old m/n-fast order strided by K/N). The +1
    // padded smem rows break 16B store alignment, so each float4 lands as
    // four scalar stores into the k-major tile.
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (vec_ok) {
            const float4* a4 = (const float4*)A;
            const float4* b4 = (const float4*)B;
            const int bk4 = BK / 4;
            for (int idx = tid; idx < BM * bk4; idx += nth) {
                int m = idx % BM, k4 = idx / BM;
                int gm = row0 + m, gk = k0 + k4 * 4;
                bool in = (gm < M) && (gk + 4 <= K);
                float4 v = in ? a4[(size_t)gm * (K / 4) + (gk / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                As[k4 * 4 + 0][m] = v.x;
                As[k4 * 4 + 1][m] = v.y;
                As[k4 * 4 + 2][m] = v.z;
                As[k4 * 4 + 3][m] = v.w;
            }
            // B float4 runs along gn (B is (K,N) row-major): the four lanes
            // of one load all belong to ROW gk — four consecutive smem
            // COLUMNS of Bs[k] (n-fast), not four k-rows.
            for (int idx = tid; idx < (BN / 4) * BK; idx += nth) {
                int n4 = idx % (BN / 4), k = idx / (BN / 4);
                int gn = col0 + n4 * 4, gk = k0 + k;
                bool in = (gn + 4 <= N) && (gk < K);
                float4 v = in ? b4[(size_t)gk * (N / 4) + (gn / 4)]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
                Bs[k][n4 * 4 + 0] = v.x;
                Bs[k][n4 * 4 + 1] = v.y;
                Bs[k][n4 * 4 + 2] = v.z;
                Bs[k][n4 * 4 + 3] = v.w;
            }
        } else {
        for (int idx = tid; idx < BM * BK; idx += nth) {
            int m = idx % BM, k = idx / BM;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int idx = tid; idx < BN * BK; idx += nth) {
            int n = idx % BN, k = idx / BN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < N && gk < K) ? B[(size_t)gk * N + gn] : 0.0f;
        }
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
    #pragma unroll
    for (int i = 0; i < RT; i++) {
        int gm = row0 + ty * RT + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < RT; j++) {
            int gn = col0 + tx * RT + j;
            if (gn < N) C[(size_t)gm * N + gn] = acc[i][j];
        }
    }
}

// z[t][r] = Σ_k x[t][k] * A[a_t][k][r]   (A layout: L x K x R)
__global__ void __launch_bounds__(256)
lora1_kernel(const float* __restrict__ x, const float* __restrict__ A,
             const int* __restrict__ adapter_ids, float* __restrict__ z,
             int T, int K, int R) {
    int tr = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int total = T * R;
    for (; tr < total; tr += stride) {
        int t = tr / R, r = tr - t * R;
        int a = adapter_ids[t];
        if (a < 0) { z[tr] = 0.0f; continue; }
        const float* xa = x + (size_t)t * K;
        const float* Aa = A + ((size_t)a * K) * R + r;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += xa[k] * Aa[(size_t)k * R];
        z[tr] = acc;
    }
}

// y[t][n] += scale * Σ_r z[t][r] * B[a_t][r][n]   (B layout: L x R x N)
__global__ void __launch_bounds__(256)
lora2_kernel(const float* __restrict__ z, const float* __restrict__ B,
             const int* __restrict__ adapter_ids, float* __restrict__ y,
             int T, int N, int R, float scale) {
    int tn = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int total = T * N;
    for (; tn < total; tn += stride) {
        int t = tn / N, n = tn - t * N;
        int a = adapter_ids[t];
        if (a < 0) continue;                 // base-only token, y already correct
        const float* Ba = B + ((size_t)a * R) * N + n;
        const float* zt = z + (size_t)t * R;
        float acc = 0.0f;
        for (int r = 0; r < R; r++) acc += zt[r] * Ba[(size_t)r * N];
        y[tn] += scale * acc;
    }
}

// x, W, A, B, adapter_ids, y are device pointers.
// CUDA-core fallback entry point (renamed from solve by round 21 so the GB10
// solution_sm121.cu can layer the 3xTF32 tensor base GEMM on top and
// delegate the small/odd shapes here).
static void multi_lora_cuda_core_solve(const float* x, const float* W, const float* A, const float* B,
                      const int* adapter_ids, float* y, int T, int K, int N, int R, int L,
                      float scale) {
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (T + BM - 1) / BM);
    mm_regblock_kernel<<<grid, block>>>(x, W, y, T, N, K);
    float* z;
    cudaMalloc(&z, (size_t)T * R * 4);
    int threads = 256;
    lora1_kernel<<<(T * R + threads - 1) / threads, threads>>>(x, A, adapter_ids, z, T, K, R);
    lora2_kernel<<<(T * N + threads - 1) / threads, threads>>>(z, B, adapter_ids, y, T, N, R, scale);
    cudaDeviceSynchronize();
    cudaFree(z);
}
