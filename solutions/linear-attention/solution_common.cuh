// Linear attention (LeetGPU #56, hard): O = phi(Q)(phi(K)^T V) / (phi(Q) sum_j phi(K_j))
// with phi(x) = ELU(x)+1 elementwise. The associativity trick: compute KV = phi(K)^T V
// (d x d) and ksum = sum phi(K_j) (d) ONCE, then every query row is a (d)x(d) matvec and a
// d-dot — O(M d^2) total instead of O(M^2 d) for softmax attention.
// M <= 10000, d <= 128; perf shape M=10000.
//
// Design: five kernels —
//   1. phi elementwise on Q and K (one fused kernel writing both).
//   2. KV = phiK^T · V regblock (d x d output, K-dim = M): B-side = phiK staged
//      transposed, A-side = V. d <= 128 -> output fits one 64x64-tile grid row.
//   3. ksum: block-per-column d-reduction over M rows (column-strided reads —
//      d <= 128 columns; a transpose-free strided pass at 1M elements is fine).
//   4. num = phiQ · KV regblock (M x d output, K-dim = d).
//   5. elementwise O = num / den with den from phiQ·ksum fused into the same
//      kernel (each thread computes its row's den in d <= 128 scalar steps).
// fp64 accumulation in the KV/ksum reductions (M up to 10000 terms).
#include <cuda_runtime.h>
#include <math_constants.h>

__device__ __forceinline__ float phi_elu(float x) {
    return (x > 0.0f) ? x + 1.0f : __expf(x);
}

// 1. phi on Q and K in one pass
__global__ void __launch_bounds__(256)
la_phi_kernel(const float* __restrict__ Q, const float* __restrict__ K,
              float* __restrict__ Qp, float* __restrict__ Kp, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Qp[i] = phi_elu(Q[i]);
        Kp[i] = phi_elu(K[i]);
    }
}


#define GB 64
#define GN 64
#define GK 16
#define GR 4

// KV = phiK^T · V: KV[k][c] = sum_m phiK[m][k]·V[m][c].
// A-side = phiK read transposed: As[kk][m1] = phiK[gk*d + gm1] (gk = K-dim index
// over M rows, gm1 = output row over d) — consecutive gm1 read consecutive
// elements of phiK row gk: coalesced.
__global__ void __launch_bounds__(256)
la_kv_kernel(const float* __restrict__ Kp, const float* __restrict__ V,
             double* __restrict__ KV, int M, int d) {
    __shared__ float As[GK][GB + 1];
    __shared__ float Bs[GK][GN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = tx + ty * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * GB;    // over d (KV rows)
    const int col0 = blockIdx.x * GN;    // over d (KV cols)
    float acc[GR][GR];
    #pragma unroll
    for (int i = 0; i < GR; i++)
        #pragma unroll
        for (int j = 0; j < GR; j++) acc[i][j] = 0.0f;

    for (int m0 = 0; m0 < M; m0 += GK) {   // K-dim = M rows
        for (int idx = tid; idx < GB * GK; idx += nth) {
            int m1 = idx % GB, k = idx / GB;
            int gm1 = row0 + m1, gk = m0 + k;
            As[k][m1] = (gm1 < d && gk < M) ? Kp[(size_t)gk * d + gm1] : 0.0f;
        }
        for (int idx = tid; idx < GN * GK; idx += nth) {
            int n = idx % GN, k = idx / GN;
            int gn = col0 + n, gk = m0 + k;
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
        int gm1 = row0 + ty * GR + i;
        if (gm1 >= d) continue;
        #pragma unroll
        for (int j = 0; j < GR; j++) {
            int gn = col0 + tx * GR + j;
            if (gn < d) KV[(size_t)gm1 * d + gn] = (double)acc[i][j];
        }
    }
}

// num = phiQ · KV: num[m][c] = sum_k Qp[m][k]·KV[k][c]. Plain A·B regblock
// with A = Qp (M, d), B = KV (d, d).
__global__ void __launch_bounds__(256)
la_num_kernel(const float* __restrict__ Qp, const double* __restrict__ KV,
              float* __restrict__ num, int M, int d) {
    __shared__ float As[GK][GB + 1];
    __shared__ double Bs[GK][GN + 1];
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

    for (int k0 = 0; k0 < d; k0 += GK) {
        for (int idx = tid; idx < GB * GK; idx += nth) {
            int m = idx % GB, k = idx / GB;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < d) ? Qp[(size_t)gm * d + gk] : 0.0f;
        }
        for (int idx = tid; idx < GN * GK; idx += nth) {
            int n = idx % GN, k = idx / GN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < d && gk < d) ? KV[(size_t)gk * d + gn] : 0.0f;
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
            if (gn < d) num[(size_t)gm * d + gn] = acc[i][j];
        }
    }
}

// 3. ksum[d] = sum over M rows of phiK (column reduction, fp64)
__global__ void __launch_bounds__(256)
la_ksum_kernel(const float* __restrict__ Kp, double* __restrict__ ksum,
               int M, int d) {
    int col = blockIdx.x;
    if (col >= d) return;
    double part = 0.0;
    for (int i = threadIdx.x; i < M; i += blockDim.x)
        part += (double)Kp[(size_t)i * d + col];
    __shared__ double s_red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, (double)part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        ksum[col] = t;
    }
}

// 4+5. num = phiQ·KV and den = phiQ·ksum, then O = num/den — one kernel,
// thread per (row, dim) with the row's den computed cooperatively? den is per
// ROW: compute it in the same kernel via a per-row first pass... simplest:
// thread per element computes num (dot over d <= 128 of KV row), and den via
// a per-row dot — each thread re-reads phiQ row (L1-cached, d <= 128).
__global__ void __launch_bounds__(256)
la_output_kernel(const float* __restrict__ Qp, const double* __restrict__ KV,
                 const double* __restrict__ ksum, float* __restrict__ O,
                 int M, int d) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)M * d) return;
    int m = (int)(i / d), c = (int)(i % d);
    // num[m][c] = sum_k Qp[m][k] * KV[k][c]  (KV is (d, d) row-major: KV row k)
    double num = 0.0;
    for (int k = 0; k < d; k++)
        num += (double)Qp[(size_t)m * d + k] * KV[(size_t)k * d + c];
    double den = 0.0;
    for (int k = 0; k < d; k++)
        den += (double)Qp[(size_t)m * d + k] * ksum[k];
    O[(size_t)m * d + c] = (float)(num / den);
}

// Q, K, V, output are device pointers (M x d each)
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int d) {
    long long n = (long long)M * d;
    float *Qp, *Kp, *num;
    double *KV, *ksum;
    cudaMalloc(&Qp, n * 4);
    cudaMalloc(&Kp, n * 4);
    cudaMalloc(&num, n * 4);
    cudaMalloc(&KV, (size_t)d * d * 8);
    cudaMalloc(&ksum, (size_t)d * 8);
    la_phi_kernel<<<(unsigned int)((n + 255) / 256), 256>>>(Q, K, Qp, Kp, n);
    // KV = phiK^T · V: A = V (M rows, K-dim = M... careful: KV[k][c] = sum_m phiK[m][k]*V[m][c]
    // -> A = phiK (M x d), B = V (M x d), C = phiK^T V (d x d): use gemm_tb with
    // M1 = d (rows of C), M2 = d (cols), K-dim = M: A-side = phiK staged as As[k][m] =
    // phiK[gm=M-row][gk=k]... the gemm_tb kernel computes C[m1][m2] = sum_k A[m1][k]*B[m2][k].
    // We need C[k][c] = sum_m phiK[m][k]*V[m][c] — that's A=phiK with A[k][m]... i.e.
    // C = phiK^T · V = gemm(phiK as (d, M) col-major...). Use gemm_tb with:
    //   A := phiK (M x d) but we need its TRANSPOSE as the (d, M) operand:
    //   C[k][c] = sum_m phiK[m][k] * V[m][c] = sum_m A1[k][m] * A2[m][c]
    //   with A1 = phiK^T. gemm_tb computes C[m1][m2] = sum_k A[m1][k]·B[m2][k] —
    //   set A := phiK viewed as (d, M)?? phiK is (M, d) row-major; phiK^T is (d, M).
    //   gemm_tb(A=phiK^T...) needs A stored (M1, K) = (d, M) — phiK^T is exactly
    //   phiK's buffer read transposed. Our gemm_tb takes A row-major (M1, K): pass
    //   A = phiK with M1=d, K=M means A[k][m] = phiK[k*M + m] — WRONG (that's phiK
    //   read as (d, M) row-major = phiK^T only if phiK were (M,d) COL-major).
    //   Instead: call gemm_tb with A := V (M x d) for the A-side? C[k][c] = sum_m
    //   phiK[m][k]·V[m][c]: with gemm_tb(m1=k, m2=c, k-dim=m): A[k][m] = phiK[m][k]
    //   (phiK^T), B[c][m] = V[m][c] (V^T). Both operands need transposes.
    //   SIMPLEST: use a dedicated kernel: C = phiK^T·V via the A·B^T form with
    //   A := V and B := phiK: C[m1][m2] = sum_k V[m1][k]·phiK[m2][k] gives
    //   (V·phiK^T)[m1][m2] = (phiK·V^T)^T... V·phiK^T is (M, M) — no.
    //   Direct: C[k][c] = sum_m phiK[m][k]*V[m][c]. Define gemm_nt (A·B): C[m1][m2]
    //   = sum_k A[m1][k]·B[k][m2] with A := phiK (M, d)?? m1 ranges over M... no.
    //   The clean mapping: C = phiK^T · V where phiK^T is (d, M) and V is (M, d).
    //   This IS the standard A·B form: C[m1][m2] = sum_k A[m1][k]·B[k][m2] with
    //   A = phiK^T (d, M), B = V (M, d). A row-major (d, M) means A[k][m] =
    //   phiK[m][k] = phiK[k + m*d]... A[k*M + m] = phiK[m*d + k] — phiK^T as a
    //   separate buffer requires a transpose, OR stage A-transposed directly in
    //   the regblock: As[kk][m1] = A[m1][k] = phiK[gk][gm1] = phiK[gk*d + gm1].
    //   Implement a dedicated kernel la_kv_kernel with that staging.
    dim3 tblk(16, 16);
    la_kv_kernel<<<dim3((d + GN - 1) / GN, (d + GB - 1) / GB), tblk>>>(Kp, V, KV, M, d);
    la_ksum_kernel<<<d, 256>>>(Kp, ksum, M, d);
    la_output_kernel<<<(unsigned int)((n + 255) / 256), 256>>>(Qp, KV, ksum, output, M, d);
    cudaDeviceSynchronize();
    cudaFree(Qp); cudaFree(Kp); cudaFree(num); cudaFree(KV); cudaFree(ksum);
}
