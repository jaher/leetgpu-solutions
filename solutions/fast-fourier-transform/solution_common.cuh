// Fast Fourier Transform (LeetGPU #39, hard): 1-D complex FFT, N up to 262,144
// (2^18), interleaved real/imag fp32, no cuFFT. Perf shape N=262144.
//
// Design: iterative Cooley-Tukey, three kernel stages (all GPU-resident):
//   1. bit-reversal permutation (one thread per element, in-place on scratch)
//   2. log2(N) = 18 butterfly stages. Small stages (span <= 32, i.e. the
//      first 5) are handled INSIDE one block with smem (block covers 1024
//      elements, butterflies within the block, one launch total); large
//      stages (span > 1024) run one thread per butterfly pair reading/
//      writing global memory directly (each thread does 2 complex mults per
//      stage — memory-coalesced since paired indices differ by half-span
//      within a 2*span window; consecutive threads cover consecutive k).
//   3. twiddle factors computed on the fly: exp(-j*2*pi*m/span) via
//      __sincosf (fast math intrinsic; 1e-3 tolerance is generous).
//
// The classic two-kernel split (smem stages + global stages) avoids the
// per-stage global round trip for the first log2(1024)=10... actually the
// smem path handles stages with span <= blockDim (1024): stages 0..9 in ONE
// launch (each block loads its 1024 elements once, does 10 stages in smem,
// stores once) — this is the "partial FFT" trick. Stages 10..17 have spans
// 2048..131072: each launch is N/2 threads doing one butterfly each with
// global reads/writes (2*span window straddles blocks — cannot stay in smem
// without the Stockham reordering).
//
// For N <= 1024 everything happens in the single smem launch.
//
// Butterfly (DIT, decimation-in-time, after bit-reversal):
//   for span = 1, 2, 4, ...:  for each pair (p, p+span) within 2*span windows:
//     t = w_m * A[p+span];  A[p+span] = A[p] - t;  A[p] = A[p] + t
//   with w_m = exp(-j*pi*m/span), m = p % span (note: pi/span because the
//   full-window twiddle is exp(-2*pi*k/(2*span)) = exp(-pi*k/span)).
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

#define FFT_SMEM_N 1024

__device__ __forceinline__ float2 cplx_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// twiddle: exp(-j*pi*m/span)
__device__ __forceinline__ float2 twiddle(int m, int span) {
    float ang = -CUDART_PI_F * (float)m / (float)span;
    float2 w;
    __sincosf(ang, &w.y, &w.x);   // sincosf(sin, cos) ordering: (sin, cos)
    return w;
}

// stage 1+2a: bit-reverse + all stages with span <= FFT_SMEM_N/2 in smem
__global__ void __launch_bounds__(1024)
fft_small_kernel(const float2* __restrict__ in, float2* __restrict__ out, int n) {
    __shared__ float2 s[FFT_SMEM_N];
    int base = blockIdx.x * FFT_SMEM_N;
    int tid = threadIdx.x;
    // load (n may be < FFT_SMEM_N: only for tiny global tests — grid covers
    // exactly ceil(n/1024) blocks; guard reads)
    int idx = base + tid;
    if (idx < n) s[tid] = in[idx];
    else s[tid] = make_float2(0.0f, 0.0f);
    __syncthreads();
    // stages: span = 1, 2, ..., FFT_SMEM_N/2 (bit-reversal was done globally)
    #pragma unroll
    for (int span = 1; span < FFT_SMEM_N; span <<= 1) {
        int window = span << 1;
        int wbase = (tid / window) * window + (tid % span);
        if (tid % window < span) {
            int p = wbase, q = wbase + span;
            float2 w = twiddle(tid % span, span);
            float2 t = cplx_mul(s[q], w);
            float2 a = s[p];
            s[p] = make_float2(a.x + t.x, a.y + t.y);
            s[q] = make_float2(a.x - t.x, a.y - t.y);
        }
        __syncthreads();
    }
    if (idx < n) out[idx] = s[tid];
}

// stage 2b: global-memory stages for span >= FFT_SMEM_N (one butterfly per thread)
__global__ void __launch_bounds__(256)
fft_large_kernel(float2* __restrict__ a, int n, int span) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int half = n >> 1;
    if (i >= half) return;
    // butterfly pairs: windows of 2*span; within a window, p in [0, span)
    int window = span << 1;
    int win = i / span;
    int m = i - win * span;          // 0..span-1
    int p = win * window + m;
    int q = p + span;
    float2 w = twiddle(m, span);
    float2 t = cplx_mul(a[q], w);
    float2 av = a[p];
    a[p] = make_float2(av.x + t.x, av.y + t.y);
    a[q] = make_float2(av.x - t.x, av.y - t.y);
}

// stage 1: global bit-reversal permutation (reverse log2n bits, swap half)
__global__ void __launch_bounds__(256)
fft_bitrev_kernel(const float2* __restrict__ in, float2* __restrict__ out,
                  int n, int bits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = __brev(i) >> (32 - bits);
    out[r] = in[i];
}

// signal, spectrum are device pointers (2*N floats each)
extern "C" void solve(const float* signal, float* spectrum, int n) {
    int bits = 0;
    while ((1 << bits) < n) bits++;
    // work buffer cached across calls (workspace-caching pattern; at
    // 0.25 ms total the per-call cudaMalloc/Free pair is measurable)
    static float2* buf = nullptr;
    static int cap = 0;
    if (cap < n) {
        if (buf) cudaFree(buf);
        cudaMalloc(&buf, (size_t)n * 8);
        cap = n;
    }
    // 1. global bit-reversal into buf
    fft_bitrev_kernel<<<(n + 255) / 256, 256>>>((const float2*)signal, buf, n, bits);
    // 2. smem stages: spans 1..512, one launch (blocks of 1024 elements;
    //    butterflies never straddle a 1024 boundary for span <= 512)
    fft_small_kernel<<<(n + FFT_SMEM_N - 1) / FFT_SMEM_N, 1024>>>(buf, buf, n);
    // 3. global stages: spans 1024..n/2
    for (int span = FFT_SMEM_N; span < n; span <<= 1) {
        int half = n >> 1;
        fft_large_kernel<<<(half + 255) / 256, 256>>>(buf, n, span);
    }
    // 4. result to spectrum (in-place from buf)
    cudaMemcpy(spectrum, buf, (size_t)n * 8, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
}
