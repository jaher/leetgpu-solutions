// GB10 benchmark: N=4,000,000 codes, k=128 (platform perf shape). Random 256-bit codes
// (each word XORed with a fixed pattern so distances spread realistically), W=8 words.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const int* codes, const int* query, int* output, int N, int k);
#define W_WORDS 8
#define NBINS 257
#define CPB 256
__global__ void __launch_bounds__(256)
hist_kernel_benchv(const int* __restrict__ codes, const int* __restrict__ query,
            int* __restrict__ block_hist, int N) {
    __shared__ int s_cnt[NBINS];
    for (int b = threadIdx.x; b < NBINS; b += blockDim.x) s_cnt[b] = 0;
    __syncthreads();
    int begin = blockIdx.x * CPB;
    int end = min(begin + CPB, N);
    for (int j = begin + threadIdx.x; j < end; j += blockDim.x) {
        const int* row = codes + (size_t)j * W_WORDS;
        int d = 0;
        #pragma unroll
        for (int w = 0; w < W_WORDS; w++) d += __popc((unsigned)(row[w] ^ query[w]));
        atomicAdd(&s_cnt[d], 1);
    }
    __syncthreads();
    int* out = block_hist + (size_t)blockIdx.x * NBINS;
    for (int b = threadIdx.x; b < NBINS; b += blockDim.x) out[b] = s_cnt[b];
}
__global__ void __launch_bounds__(257)
scan_kernel_benchv(const int* __restrict__ block_hist, int* __restrict__ place_start,
            int num_blocks, int N) {
    __shared__ int s_tot[NBINS];
    __shared__ int s_start[NBINS];
    int b = threadIdx.x;
    int tot = 0;
    if (b < NBINS) {
        for (int c = 0; c < num_blocks; c++) tot += block_hist[(size_t)c * NBINS + b];
        s_tot[b] = tot;
    }
    __syncthreads();
    if (b == 0) {
        int run = 0;
        for (int bb = 0; bb < NBINS; bb++) { s_start[bb] = run; run += s_tot[bb]; }
    }
    __syncthreads();
    if (b < NBINS) {
        int run = s_start[b];
        for (int c = 0; c < num_blocks; c++) {
            place_start[(size_t)c * NBINS + b] = run;
            run += block_hist[(size_t)c * NBINS + b];
        }
    }
}
__global__ void __launch_bounds__(256)
place_kernel_benchv(const int* __restrict__ codes, const int* __restrict__ query,
             const int* __restrict__ place_start, int* __restrict__ output,
             int N, int k) {
    __shared__ int s_wc[CPB / 32][NBINS];
    for (int i = threadIdx.x; i < (CPB / 32) * NBINS; i += blockDim.x)
        ((int*)s_wc)[i] = 0;
    __syncthreads();
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int d = 0;
    if (j < N) {
        const int* row = codes + (size_t)j * W_WORDS;
        #pragma unroll
        for (int w = 0; w < W_WORDS; w++) d += __popc((unsigned)(row[w] ^ query[w]));
    } else {
        d = -1;
    }
    unsigned m = __match_any_sync(0xffffffffu, d);
    int intra = __popc(m & ((1u << lane) - 1));
    if (lane == __ffs(m) - 1 && d >= 0) s_wc[warp][d] = __popc(m);
    __syncthreads();
    int cross = 0;
    if (j < N) {
        for (int wq = 0; wq < warp; wq++) cross += s_wc[wq][d];
    }
    int r = place_start[(size_t)blockIdx.x * NBINS + d] + intra + cross;
    if (j < N && r < k) output[r] = j;
}
int main() {
    int N = 4000000, k = 128;
    std::vector<int> codes((size_t)N * W_WORDS), query(W_WORDS);
    srand(42);
    for (auto& v : codes) v = (int)((unsigned)rand() * 2654435761u ^ 0x0F0F0F0Fu);
    for (auto& v : query) v = (int)((unsigned)rand() * 40503u ^ 0x0F0F0F0Fu);
    int* dc; cudaMalloc(&dc, codes.size()*4);
    int* dq; cudaMalloc(&dq, W_WORDS*4);
    int* dout; cudaMalloc(&dout, (size_t)k*4);
    cudaMemcpy(dc, codes.data(), codes.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, query.data(), W_WORDS*4, cudaMemcpyHostToDevice);
    int blocks = (N + CPB - 1) / CPB;   // 15625 blocks
    int* block_hist;  cudaMalloc(&block_hist,  (size_t)blocks * NBINS * 4);
    int* place_start; cudaMalloc(&place_start, (size_t)blocks * NBINS * 4);
    // warmup
    hist_kernel_benchv<<<blocks, 256>>>(dc, dq, block_hist, N);
    scan_kernel_benchv<<<1, 257>>>(block_hist, place_start, blocks, N);
    place_kernel_benchv<<<blocks, CPB>>>(dc, dq, place_start, dout, N, k);
    cudaDeviceSynchronize();
    cudaEvent_t t0, t1, th, ts;
    cudaEventCreate(&t0); cudaEventCreate(&t1); cudaEventCreate(&th); cudaEventCreate(&ts);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        hist_kernel_benchv<<<blocks, 256>>>(dc, dq, block_hist, N);
        cudaEventRecord(th);
        scan_kernel_benchv<<<1, 257>>>(block_hist, place_start, blocks, N);
        cudaEventRecord(ts);
        place_kernel_benchv<<<blocks, CPB>>>(dc, dq, place_start, dout, N, k);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms, mh, msh, mshp;
        cudaEventElapsedTime(&ms, t0, t1);
        cudaEventElapsedTime(&mh, t0, th);
        cudaEventElapsedTime(&msh, th, ts);
        cudaEventElapsedTime(&mshp, ts, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms (hist %.3f | scan %.3f | place %.3f)\n", r, ms, mh, msh, mshp);
    }
    printf("BEST: %.3f ms  (codes 128.0 MB read twice + 16 MB hist table x3 = ~304 MB -> %.0f GB/s effective)\n",
           best, 304.0/ (best/1000.0) / 1000.0);

    // ---- solve()-direct timing (round 26) ----
    // The block above times THIS FILE'S kernels, which are a frozen copy of an
    // older design. Round 24 p09 found the same trap on grouped-gemm, where the
    // queued baseline predated the shipped tensor path by 1.8x. Time solve()
    // too, so the shipped path has a number of its own.
    {
        cudaEvent_t a, b2;
        cudaEventCreate(&a); cudaEventCreate(&b2);
        for (int w = 0; w < 3; w++) solve(dc, dq, dout, N, k);
        cudaDeviceSynchronize();
        float sb = 1e9f;
        for (int r = 0; r < 10; r++) {
            cudaEventRecord(a);
            solve(dc, dq, dout, N, k);
            cudaEventRecord(b2);
            cudaDeviceSynchronize();
            float ms; cudaEventElapsedTime(&ms, a, b2);
            if (ms < sb) sb = ms;
        }
        printf("solve() (shipped path): %.3f ms  -> %.0f GB/s effective\n",
               sb, 304.0 / (sb / 1000.0) / 1000.0);
    }
    cudaFree(dc); cudaFree(dq); cudaFree(dout);
    return 0;
}
