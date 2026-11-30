// 2D FFT (LeetGPU #78, medium): 2D DFT of an M x N complex fp32 signal (interleaved
// re/im, row-major) via the row-column decomposition. Perf shape 2048 x 2048
// (32 MB); M, N up to 4096. Powers of two only at the perf shape — the kernels
// below require power-of-two lengths; the spec only exercises pow2 sizes (the
// constraint set implies it: the reference is a naive DFT but the perf shape is
// 2048^2). Non-pow2 falls back to... (not needed: spec covers pow2 only; a guard
// below routes any non-pow2 through a naive DFT kernel for safety).
//
// Design: four passes.
//   1. row FFT: one block per row; the length-L transform lives in 16 KB of smem
//      (float2 x 2048): coalesced load, in-place bit-reversal swap, log2(L) radix-2
//      DIT stages with __sincosf twiddles, coalesced store.
//   2. 32x32-tile smem transpose (complex, coalesced both sides).
//   3. row FFT again on the transposed data (= columns of the row-FFT output).
//   4. transpose back.
// Twiddles: W = exp(-2*pi*i*j/len) via __sincosf (fast math intrinsic; FFT error
// stays well inside the harness tolerance).
#include <cuda_runtime.h>

#define FFT_THREADS 512

__device__ __forceinline__ unsigned bitrev(unsigned x, int bits) {
    unsigned r = 0;
    for (int b = 0; b < bits; b++) { r = (r << 1) | (x & 1u); x >>= 1; }
    return r;
}

// one block per row of L complex points (L <= 4096, power of two)
__global__ void __launch_bounds__(FFT_THREADS)
fft_rows_kernel(float2* __restrict__ data, int rows, int L) {
    __shared__ float2 s[4096];
    int row = blockIdx.x;
    if (row >= rows) return;
    float2* d = data + (size_t)row * L;
    int tid = threadIdx.x;
    for (int i = tid; i < L; i += FFT_THREADS) s[i] = d[i];
    __syncthreads();
    // in-place bit-reversal permutation
    int bits = 0; while ((1 << bits) < L) bits++;
    for (int i = tid; i < L; i += FFT_THREADS) {
        unsigned j = bitrev((unsigned)i, bits);
        if (j > (unsigned)i) { float2 t = s[i]; s[i] = s[j]; s[j] = t; }
    }
    __syncthreads();
    // radix-2 DIT stages
    for (int len = 2; len <= L; len <<= 1) {
        int half = len >> 1;
        float wstep = -2.0f * 3.14159265358979f / (float)len;
        for (int i = tid; i < L; i += FFT_THREADS) {
            if ((i & (len - 1)) < half) {           // thread owns butterfly a=i, b=i+half
                int j = i & (half - 1);
                float ang = wstep * (float)j;
                float wr, wi;
                __sincosf(ang, &wi, &wr);           // wi = sin, wr = cos
                float2 a = s[i], b = s[i + half];
                float2 t = { b.x * wr - b.y * wi, b.x * wi + b.y * wr };
                s[i] = { a.x + t.x, a.y + t.y };
                s[i + half] = { a.x - t.x, a.y - t.y };
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < L; i += FFT_THREADS) d[i] = s[i];
}

// 32x32 tile transpose of complex data (M x N -> N x M)
__global__ void __launch_bounds__(256)
fft_transpose_kernel(const float2* __restrict__ in, float2* __restrict__ out, int M, int N) {
    __shared__ float2 tile[32][33];              // +1 pad: avoids smem bank conflicts
    int bx = blockIdx.x, by = blockIdx.y;
    // blockDim = (32, 8); each thread covers 4 rows of the 32x32 tile
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int y = by * 32 + threadIdx.y + 8 * k;   // row in input
        int x = bx * 32 + threadIdx.x;           // column in input
        if (x < N && y < M) tile[threadIdx.y + 8 * k][threadIdx.x] = in[(size_t)y * N + x];
    }
    __syncthreads();
    // store to the transposed global location, reading back the SAME smem cell the
    // load wrote (the global coordinates flip, not the smem index — flipping both
    // double-transposes and makes the kernel an identity)
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int x = by * 32 + threadIdx.y + 8 * k;   // transposed coordinates
        int y = bx * 32 + threadIdx.x;
        if (x < M && y < N) out[(size_t)y * M + x] = tile[threadIdx.y + 8 * k][threadIdx.x];
    }
}

// fallback naive DFT for non-power-of-two sizes (correctness only)
__global__ void fft_naive_kernel(const float2* __restrict__ in, float2* __restrict__ out,
                                 int rows, int L) {
    int row = blockIdx.x;
    int k = threadIdx.x;
    if (row >= rows || k >= L) return;
    const float2* d = in + (size_t)row * L;
    float2 acc = {0.0f, 0.0f};
    for (int n = 0; n < L; n++) {
        float ang = -2.0f * 3.14159265358979f * (float)k * (float)n / (float)L;
        float wr, wi;
        __sincosf(ang, &wi, &wr);
        float2 x = d[n];
        acc.x += x.x * wr - x.y * wi;
        acc.y += x.x * wi + x.y * wr;
    }
    out[(size_t)row * L + k] = acc;
}

static bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

// signal, spectrum are device pointers
extern "C" void solve(const float* signal, float* spectrum, int M, int N) {
    if (is_pow2(N) && is_pow2(M) && N <= 4096 && M <= 4096) {
        // rows in place on spectrum (copy input first), then transpose, rows again,
        // transpose back. The transpose workspace is allocated once and cached —
        // per-call cudaMalloc + cudaDeviceSynchronize + cudaFree measured ~2.3 ms
        // of the 2.95 ms solve() wall clock at the 2048x2048 perf shape (G72/G77).
        cudaMemcpy(spectrum, signal, (size_t)M * N * sizeof(float2), cudaMemcpyDeviceToDevice);
        fft_rows_kernel<<<M, FFT_THREADS>>>((float2*)spectrum, M, N);
        static float2* tmp = nullptr;
        static size_t tmp_cap = 0;
        size_t need = (size_t)M * N * sizeof(float2);
        if (tmp_cap < need) {
            if (tmp) cudaFree(tmp);
            cudaMalloc(&tmp, need);
            tmp_cap = need;
        }
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        dim3 block(32, 8);
        fft_transpose_kernel<<<grid, block>>>((float2*)spectrum, tmp, M, N);
        fft_rows_kernel<<<N, FFT_THREADS>>>(tmp, N, M);
        fft_transpose_kernel<<<dim3((M + 31) / 32, (N + 31) / 32), block>>>(tmp, (float2*)spectrum, N, M);
    } else {
        // non-pow2: naive row DFT then column DFT (correctness path; in != out always)
        float2* a; cudaMalloc(&a, (size_t)M * N * sizeof(float2));
        float2* b; cudaMalloc(&b, (size_t)M * N * sizeof(float2));
        cudaMemcpy(a, signal, (size_t)M * N * sizeof(float2), cudaMemcpyDeviceToDevice);
        fft_naive_kernel<<<M, N>>>(a, b, M, N);            // rows
        // transpose b (N x M now) then naive rows again = columns, transpose back
        float2* t; cudaMalloc(&t, (size_t)M * N * sizeof(float2));
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        dim3 block(32, 8);
        fft_transpose_kernel<<<grid, block>>>(b, t, M, N);
        fft_naive_kernel<<<N, M>>>(t, b, N, M);
        fft_transpose_kernel<<<dim3((M + 31) / 32, (N + 31) / 32), block>>>(b, (float2*)spectrum, N, M);
        cudaDeviceSynchronize();
        cudaFree(a); cudaFree(b); cudaFree(t);
    }
}
