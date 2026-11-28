// GEMM (LeetGPU #22) — variant benchmark on GB10 (sm_121), per PERFORMANCE.md.
// Variants:
//   v0 naive            — one thread per output, fp32 acc (current solution.cu)
//   v1 tiled smem 16x16 — shared-memory tiling, TILE=16
//   v2 tiled smem 32x32 — larger tiles
//   v3 tiled 32x32 + double buffering
//   v4 tiled 64x64 + register blocking 4x4/thread
//   v5 v4 + float4 vectorized loads (16B)
//   v6 tensor-core WMMA 16x16x16 fp16->fp32
// Benchmark: M=N=K=1024 (perf shape), fp16 in / fp16 out, fp32 accumulate.
// Reports ms and GFLOPS per variant.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

using namespace nvcuda;

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)

// ---------- v0: naive ----------
__global__ void gemm_naive(const half* A, const half* B, half* C, int M, int N, int K,
                           float alpha, float beta) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    const half* a = A + (size_t)row * K;
    for (int k = 0; k < K; k++) acc += __half2float(a[k]) * __half2float(B[(size_t)k * N + col]);
    float c_old = __half2float(C[(size_t)row * N + col]);
    C[(size_t)row * N + col] = __float2half(alpha * acc + beta * c_old);
}

// ---------- v1/v2/v3: shared-memory tiled ----------
template <int TILE, int DBUF>
__global__ void gemm_tiled(const half* A, const half* B, half* C, int M, int N, int K,
                           float alpha, float beta) {
    __shared__ half As[DBUF][TILE][TILE];
    __shared__ half Bs[DBUF][TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;
    #pragma unroll 1
    for (int t = 0; t < num_tiles; t++) {
        int buf = t % DBUF;
        int k0 = t * TILE;
        int ak = k0 + threadIdx.x;
        int bk = k0 + threadIdx.y;
        As[buf][threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[(size_t)row * K + ak] : __float2half(0.0f);
        Bs[buf][threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[(size_t)bk * N + col] : __float2half(0.0f);
        if (DBUF > 1 && t + 1 < num_tiles) {
            // prefetch next tile into the other buffer before compute
            int nbuf = (t + 1) % DBUF;
            int nak = k0 + TILE + threadIdx.x;
            int nbk = k0 + TILE + threadIdx.y;
            int nrow = blockIdx.y * TILE + threadIdx.y;
            int ncol = blockIdx.x * TILE + threadIdx.x;
            As[nbuf][threadIdx.y][threadIdx.x] = (nrow < M && nak < K) ? A[(size_t)nrow * K + nak] : __float2half(0.0f);
            Bs[nbuf][threadIdx.y][threadIdx.x] = (nbk < K && ncol < N) ? B[(size_t)nbk * N + ncol] : __float2half(0.0f);
        }
        __syncthreads();
        const half* at = &As[buf][threadIdx.y][0];
        const half* bt = &Bs[buf][0][threadIdx.x];
        #pragma unroll 8
        for (int kk = 0; kk < TILE; kk++) {
            float av = __half2float(at[kk * TILE]);
            float bv = __half2float(bt[kk * TILE]);
            acc += av * bv;
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        float c_old = __half2float(C[(size_t)row * N + col]);
        C[(size_t)row * N + col] = __float2half(alpha * acc + beta * c_old);
    }
}

// ---------- v4: 64x64 tile, 4x4 register blocking ----------
template <int TILE, int RB>
__global__ void gemm_regblock(const half* A, const half* B, half* C, int M, int N, int K,
                              float alpha, float beta) {
    // each thread computes RB x RB outputs; block covers TILE x TILE
    // blockDim = TILE/RB x TILE/RB
    __shared__ half As[TILE][TILE];
    __shared__ half Bs[TILE][TILE];
    int ty = threadIdx.y;  // 0..TILE/RB
    int tx = threadIdx.x;
    int row0 = blockIdx.y * TILE + ty * RB;
    int col0 = blockIdx.x * TILE + tx * RB;
    float acc[RB][RB];
    #pragma unroll
    for (int i = 0; i < RB; i++)
        #pragma unroll
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; t++) {
        // cooperatively load TILE x TILE of A and B (one element per thread pair)
        #pragma unroll
        for (int i = 0; i < TILE; i += (TILE/RB)) {
            int r = blockIdx.y * TILE + i + ty/RB; // approximate cooperative load
            (void)r;
        }
        // simpler: each thread loads RB x RB elements of each matrix
        #pragma unroll
        for (int i = 0; i < RB; i++) {
            int r = row0 + i;
            int c = t * TILE + tx * RB;
            #pragma unroll
            for (int j = 0; j < RB; j++)
                As[i + ty*RB][tx*RB + j] = (r < M && c + j < K) ? A[(size_t)r*K + c + j] : __float2half(0.f);
            int r2 = t * TILE + ty*RB;
            int c2 = col0 + i;
            #pragma unroll
            for (int j = 0; j < RB; j++)
                Bs[ty*RB + j][tx*RB + i] = (r2 + j < K && c2 < N) ? B[(size_t)(r2+j)*N + c2] : __float2half(0.f);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < TILE; kk++) {
            float a_reg[RB], b_reg[RB];
            #pragma unroll
            for (int i = 0; i < RB; i++) a_reg[i] = __half2float(As[ty*RB + i][kk]);
            #pragma unroll
            for (int j = 0; j < RB; j++) b_reg[j] = __half2float(Bs[kk][tx*RB + j]);
            #pragma unroll
            for (int i = 0; i < RB; i++)
                #pragma unroll
                for (int j = 0; j < RB; j++) acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < RB; i++)
        #pragma unroll
        for (int j = 0; j < RB; j++) {
            int r = row0 + i, c = col0 + j;
            if (r < M && c < N) {
                float c_old = __half2float(C[(size_t)r*N + c]);
                C[(size_t)r*N + c] = __float2half(alpha * acc[i][j] + beta * c_old);
            }
        }
}

// ---------- v6: WMMA tensor cores, 16x16x16 fragments ----------
__global__ void gemm_wmma(const half* A, const half* B, half* C, int M, int N, int K,
                          float alpha, float beta) {
    // one warp computes a 16x16 output tile
    warp_tile:
    int warp_id = (blockIdx.y * gridDim.x + blockIdx.x) ;  // one warp per block for simplicity
    (void)warp_id;
    int tile_m = blockIdx.y * 16;
    int tile_n = blockIdx.x * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
        // B accessed as B[k*N + n] -> for matrix_b col_major we need B^T layout...
        // B[k*N+n] with n contiguous IS column-major of shape (N,K)? col_major
        // (16x16) means element (i,j) at ptr[i + j*16] i.e. row-major of the
        // transpose. We want frag_b(i=k, j=n) = B[(k0+i)*N + (tile_n+j)].
        // col_major: elem(i,j) at base[i + j*16] -> base[j*16 + i] = B[(k0)*N + tile_n + j*N + i]
        // not contiguous. Use row_major with elem(i,j) at base[i*16+j]:
        // base[i*16+j] = B[(k0+i)*N + tile_n+j] -> load pointer &B[(k0)*N + tile_n], stride N. row_major works.
        wmma::load_matrix_sync(a_frag, A + (size_t)tile_m * K + k0, K);
        wmma::load_matrix_sync(b_frag, B + (size_t)k0 * N + tile_n, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    // C accumulation with beta
    int lane = threadIdx.x;
    // store via fragments directly (alpha/beta applied elementwise after)
    // simple path: write fp32 results to shared, then combine with C
    __shared__ float smem_c[16*16];
    wmma::store_matrix_sync(smem_c, c_frag, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = lane; idx < 256; idx += 32) {
        int r = tile_m + idx / 16, c = tile_n + idx % 16;
        if (r < M && c < N) {
            float c_old = __half2float(C[(size_t)r*N + c]);
            C[(size_t)r*N + c] = __float2half(alpha * smem_c[idx] + beta * c_old);
        }
    }
}

// ---------- harness ----------
static void fill_half_rand(half* d, size_t n, unsigned seed) {
    half* h = (half*)malloc(n * sizeof(half));
    srand(seed);
    for (size_t i = 0; i < n; i++) h[i] = __float2half((float)(rand()%2000-1000)/1000.0f);
    CHECK(cudaMemcpy(d, h, n*sizeof(half), cudaMemcpyHostToDevice));
    free(h);
}

enum Variant { V_NAIVE, V_T16, V_T32, V_T32DB, V_RB64, V_WMMA };
static double bench(Variant v, const char* name, const half* A, const half* B, half* C,
                    int M, int N, int K, float alpha, float beta,
                    int iters) {
    dim3 grid16((N+15)/16, (M+15)/16), block16(16,16);
    dim3 grid32((N+31)/32, (M+31)/32), block32(32,32);
    dim3 grid64((N+63)/64, (M+63)/64), block64(64,64);
    dim3 gridw((N+15)/16, (M+15)/16);
    auto run1 = [&]() {
        switch (v) {
        case V_NAIVE: gemm_naive<<<grid16, block16>>>(A,B,C,M,N,K,alpha,beta); break;
        case V_T16: gemm_tiled<16,1><<<grid16, block16>>>(A,B,C,M,N,K,alpha,beta); break;
        case V_T32: gemm_tiled<32,1><<<grid32, block32>>>(A,B,C,M,N,K,alpha,beta); break;
        case V_T32DB: gemm_tiled<32,2><<<grid32, block32>>>(A,B,C,M,N,K,alpha,beta); break;
        case V_RB64: gemm_regblock<64,4><<<grid64, dim3(16,16)>>>(A,B,C,M,N,K,alpha,beta); break;
        case V_WMMA: gemm_wmma<<<gridw, 32>>>(A,B,C,M,N,K,alpha,beta); break;
        }
    };
    run1();  // warmup
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; i++) run1();
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    ms /= iters;
    double gflops = 2.0 * M * N * K / (ms * 1e6);
    printf("%-38s %8.3f ms  %8.1f GFLOPS\n", name, ms, gflops);
    CHECK(cudaEventDestroy(t0)); CHECK(cudaEventDestroy(t1));
    return ms;
}

int main() {
    int M = 1024, N = 1024, K = 1024;
    float alpha = 1.0f, beta = 1.0f;
    size_t na = (size_t)M*K, nb = (size_t)K*N, nc = (size_t)M*N;
    half *A, *B, *C;
    CHECK(cudaMalloc(&A, na*2)); CHECK(cudaMalloc(&B, nb*2)); CHECK(cudaMalloc(&C, nc*2));
    fill_half_rand(A, na, 1); fill_half_rand(B, nb, 2); fill_half_rand(C, nc, 3);

    printf("GEMM variants on GB10 (sm_121): M=N=K=%d, fp16 in/out fp32 acc\n", M);
    bench(V_NAIVE,  "v0 naive (current solution.cu)", A,B,C,M,N,K,alpha,beta, 10);
    bench(V_T16,    "v1 smem tile 16x16",             A,B,C,M,N,K,alpha,beta, 10);
    bench(V_T32,    "v2 smem tile 32x32",             A,B,C,M,N,K,alpha,beta, 10);
    bench(V_T32DB,  "v3 smem 32x32 double-buffer",    A,B,C,M,N,K,alpha,beta, 10);
    bench(V_RB64,   "v4 tile 64x64 regblock 4x4",     A,B,C,M,N,K,alpha,beta, 10);
    bench(V_WMMA,   "v6 WMMA 16x16x16 tensor core",   A,B,C,M,N,K,alpha,beta, 10);
    return 0;
}
