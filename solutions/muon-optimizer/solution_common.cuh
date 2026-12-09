// Muon optimizer step (LeetGPU #151, medium): V = momentum*Buf + G, then 5 quintic
// Newton-Schulz steps (a=3.4445, b=-4.7750, c=2.0315) on X0 = V/(||V||_F + 1e-7),
// output = X * sqrt(max(M,N)). fp32 GEMM mandated (no TF32/fp16 operands).
// Perf shape M=N=1024.
//
// Design: the proven fp32 regblock SGEMM (64x64 tile, 4x4 register micro-tile,
// padded smem — ~5 TFLOPS on GB10) for the two GEMMs per Newton-Schulz step:
//   A = X X^T      (GEMM against a transposed copy of X),
//   T = B X        (GEMM), then X = a*X + T (elementwise).
// A^2 term is elementwise (B = b*A + c*A∘A). Setup: V = momentum*Buf + G streamed
// with per-block sumsq partials (double), single-block Frobenius reduce, scale.
#include <cuda_runtime.h>

#define MM_BM 64
#define MM_BN 64
#define MM_BK 16
#define MM_RT 4

// C(M,N) = A(M,K) * B(K,N), row-major, bounds-checked (regblock SGEMM, fp32 only)
__global__ void __launch_bounds__(256)
mm_regblock_kernel(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[MM_BK][MM_BM + 1];
    __shared__ float Bs[MM_BK][MM_BN + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;
    const int row0 = blockIdx.y * MM_BM;
    const int col0 = blockIdx.x * MM_BN;
    float acc[MM_RT][MM_RT];
    #pragma unroll
    for (int i = 0; i < MM_RT; i++)
        #pragma unroll
        for (int j = 0; j < MM_RT; j++) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += MM_BK) {
        for (int idx = tid; idx < MM_BM * MM_BK; idx += nth) {
            int m = idx % MM_BM, k = idx / MM_BM;
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int idx = tid; idx < MM_BN * MM_BK; idx += nth) {
            int n = idx % MM_BN, k = idx / MM_BN;
            int gn = col0 + n, gk = k0 + k;
            Bs[k][n] = (gn < N && gk < K) ? B[(size_t)gk * N + gn] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < MM_BK; kk++) {
            float ar[MM_RT], br[MM_RT];
            #pragma unroll
            for (int i = 0; i < MM_RT; i++) ar[i] = As[kk][ty * MM_RT + i];
            #pragma unroll
            for (int j = 0; j < MM_RT; j++) br[j] = Bs[kk][tx * MM_RT + j];
            #pragma unroll
            for (int i = 0; i < MM_RT; i++)
                #pragma unroll
                for (int j = 0; j < MM_RT; j++) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < MM_RT; i++) {
        int gm = row0 + ty * MM_RT + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < MM_RT; j++) {
            int gn = col0 + tx * MM_RT + j;
            if (gn < N) C[(size_t)gm * N + gn] = acc[i][j];
        }
    }
}

// 32x32 tile transpose (fp32)
__global__ void __launch_bounds__(256)
mm_transpose_kernel(const float* __restrict__ in, float* __restrict__ out, int R, int Cc) {
    __shared__ float tile[32][33];
    int bx = blockIdx.x, by = blockIdx.y;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int y = by * 32 + threadIdx.y + 8 * k;
        int x = bx * 32 + threadIdx.x;
        if (x < Cc && y < R) tile[threadIdx.y + 8 * k][threadIdx.x] = in[(size_t)y * Cc + x];
    }
    __syncthreads();
    // store: the global coordinates flip (row x, col y), the smem cell does NOT —
    // reading the transposed smem cell here double-flips and corrupts the transpose
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int xr = bx * 32 + threadIdx.x;             // row in output (Cc x R)
        int yc = by * 32 + threadIdx.y + 8 * k;     // col in output
        if (xr < Cc && yc < R) out[(size_t)xr * R + yc] = tile[threadIdx.y + 8 * k][threadIdx.x];
    }
}

// B = b*A + c*A^2 where A^2 is the MATRIX product A*A (not elementwise — the
// elementwise misread made the iteration diverge to 1e24)
// B_out = b*A_in + c*B_in (B_in holds A*A)
__global__ void mm_axpy2_kernel(float* __restrict__ B, const float* __restrict__ A,
                                int total, float b, float c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < total; i += stride) B[i] = b * A[i] + c * B[i];
}
// X = a*X + T (elementwise over M*N)
__global__ void mm_axpy_kernel(float* __restrict__ X, const float* __restrict__ T,
                               int total, float a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < total; i += stride) X[i] = a * X[i] + T[i];
}

// V = momentum*Buf + G with per-block sumsq partials (double)
__global__ void muon_v_kernel(const float* __restrict__ G, const float* __restrict__ Buf,
                              float* __restrict__ V, float* __restrict__ partials,
                              int total, float momentum) {
    __shared__ double s_red[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    double p = 0.0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        float v = momentum * Buf[i] + G[i];
        V[i] = v;
        p += (double)v * (double)v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        p += __shfl_xor_sync(0xffffffffu, (double)p, off);
    if (lane == 0) s_red[warp] = p;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        partials[blockIdx.x] = (float)t;
    }
}

// reduce partials (1 block) into s_red[0] = 1/(sqrt(sum)+1e-7), then scale V in place
__global__ void muon_scale_kernel(const float* __restrict__ partials, float* __restrict__ V,
                                  int num_partials, int total) {
    __shared__ double s_red[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    double p = 0.0;
    for (int i = tid; i < num_partials; i += blockDim.x) p += (double)partials[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        p += __shfl_xor_sync(0xffffffffu, (double)p, off);
    if (lane == 0) s_red[warp] = p;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        s_red[1] = 1.0 / (sqrt(t) + 1e-7);
    }
    __syncthreads();
    float inv = (float)s_red[1];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < total; i += stride) V[i] *= inv;
}

// X *= s (elementwise)
__global__ void mm_scale_kernel(float* __restrict__ X, int total, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < total; i += stride) X[i] *= s;
}

// G, Buf, output are device pointers.
// gemm_hook != NULL replaces every mm_regblock_kernel launch with the
// caller's tensor path (the hook owns the whole C = A*B product for its
// gated shapes; setup, transpose, elementwise combines and the final
// scale are unchanged).
static void muon_cuda_core_solve(const float* G, const float* Buf, float* output, int M, int N,
                                 float momentum,
                                 void (*gemm_hook)(const float*, const float*, float*, int, int, int)) {
    int total = M * N;
    int mm = M * M;
    // scratch cached across calls (workspace-caching pattern): the six
    // per-call cudaMalloc/Free pairs measure 4.1 ms per solve() call in
    // isolation — 24% of the wall once the round-18 tensor GEMMs made the
    // kernels 1.8x faster (round 9's NEGLIGIBLE verdict was scale-dependent).
    static float *X = nullptr, *T = nullptr, *A = nullptr, *B = nullptr,
                 *Xt = nullptr, *partials = nullptr;
    static size_t cap_total = 0, cap_mm = 0, cap_nb = 0;
    int nb = (total + 255) / 256;
    if (cap_total < (size_t)total || cap_mm < (size_t)mm || cap_nb < (size_t)nb) {
        if (X) { cudaFree(X); cudaFree(T); cudaFree(A); cudaFree(B); cudaFree(Xt); cudaFree(partials); }
        cudaMalloc(&X, (size_t)total * 4);
        cudaMalloc(&T, (size_t)total * 4);
        cudaMalloc(&A, (size_t)mm * 4);
        cudaMalloc(&B, (size_t)mm * 4);
        cudaMalloc(&Xt, (size_t)total * 4);
        cudaMalloc(&partials, (size_t)nb * 4);
        cap_total = total; cap_mm = mm; cap_nb = nb;
    }
    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;

    // setup
    muon_v_kernel<<<nb, 256>>>(G, Buf, X, partials, total, momentum);
    muon_scale_kernel<<<nb, 256>>>(partials, X, nb, total);

    // 5 Newton-Schulz steps
    dim3 gblock(16, 16);
    for (int step = 0; step < 5; step++) {
        // Xt = X^T (N x M view)
        mm_transpose_kernel<<<dim3((N + 31) / 32, (M + 31) / 32), dim3(32, 8)>>>(X, Xt, M, N);
        // A = X * Xt : (M,N) x (N,M) -> (M,M)
        if (gemm_hook) {
            gemm_hook(X, Xt, A, M, M, N);
        } else {
            dim3 gA((M + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);
            mm_regblock_kernel<<<gA, gblock>>>(X, Xt, A, M, M, N);
        }
        // A2 = A*A (matrix square), then B = b*A + c*A2 (elementwise combine)
        if (gemm_hook) {
            gemm_hook(A, A, B, M, M, M);
        } else {
            dim3 gA((M + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);
            mm_regblock_kernel<<<gA, gblock>>>(A, A, B, M, M, M);
        }
        mm_axpy2_kernel<<<(mm + 255) / 256, 256>>>(B, A, mm, b, c);
        // T = B * X : (M,M) x (M,N) -> (M,N)
        if (gemm_hook) {
            gemm_hook(B, X, T, M, N, M);
        } else {
            dim3 gT((N + MM_BN - 1) / MM_BN, (M + MM_BM - 1) / MM_BM);
            mm_regblock_kernel<<<gT, gblock>>>(B, X, T, M, N, M);
        }
        // X = a*X + T
        mm_axpy_kernel<<<(total + 255) / 256, 256>>>(X, T, total, a);
    }
    // output = X * sqrt(max(M,N))
    float scale = sqrtf((float)(M > N ? M : N));
    mm_scale_kernel<<<(total + 255) / 256, 256>>>(X, total, scale);
    cudaMemcpy(output, X, (size_t)total * 4, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
}
