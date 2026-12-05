// Ordinary Least Squares (LeetGPU #33, medium): beta = (X^T X)^{-1} X^T y for
// X (n_samples, n_features), y (n_samples). X^T X is (F, F) with F <= 1000 and
// full rank. Perf shape n_features=32, n_samples=32 (tiny!); largest tested
// F=1000 needs a 1000x1000 solve.
//
// Design: three stages.
//   1. Gram matrix G = X^T X (F x F) and moment vector b = X^T y (F):
//      one kernel, block per (i, j) pair of feature columns — thread-strided
//      dot products over n_samples. G is symmetric; compute upper triangle
//      and mirror. F <= 1000 -> <= 500k column-pair blocks is overkill;
//      instead: block per feature i, threads j >= i compute G[i][j] jointly...
//      Simplest robust scheme: 2D grid (F x F/2 with mirror). Perf shape F=32:
//      1024 dots of 32 elements — trivial. F=1000: 1M dots of 100k — the grid
//      must be (F, F) with each block a column-pair dot (1000 blocks of 256
//      threads, each doing a 100k-element dot = 400KB strided reads).
//      Column i of X strided by F — coalescing: threads read X[k*F + i] for
//      k = tid, tid+blockDim... consecutive threads read consecutive k for
//      FIXED i -> stride F*4 bytes apart. Poor. Better: transpose X once into
//      column-major scratch (XT[j*F... no — transpose to (F, n): XTc[i*n + k])
//      so column dots become contiguous row dots.
//   2. Cholesky solve of G beta = b (G positive-definite since X full rank):
//      SINGLE THREAD on GPU (F <= 1000 -> F^3/6 = 1.7e8 flops, ~50ms single
//      thread? too slow). Instead: blocked Cholesky on GPU is overkill; do
//      Cholesky in fp64 on the HOST (F=1000: 1.7e8 fp64 flops ~ 0.5-1s? too
//      slow for perf bar). GPU single-BLOCK Cholesky: F=1000 needs 1000^2 smem
//      = 4MB > 96KB. Tile it: column-block Cholesky with global memory, one
//      block per column step (F sequential steps, block does rank-update of
//      the trailing submatrix — F=1000: 1000 launches, each block updates up
//      to 1000x1000... 5e8 ops per launch average 1.7e5? no).
//      PRAGMATIC: F <= 1000. A single block with F=1000 can't hold G in smem,
//      but Cholesky is row-recursive: L row i depends on rows < i. One block
//      of 1024 threads, G in GLOBAL memory, each row i computed by the block
//      cooperatively (threads 0..i compute L[i][j] for j <= i in parallel with
//      a dot over L[i][k]*L[j][k] k < j — needs sync per element? No: for row
//      i, L[i][j] for j = 0..i are sequentially dependent (each needs the
//      previous)... left-looking: L[i][j] = (G[i][j] - sum_{k<j} L[i][k]L[j][k])
//      / L[j][j]. The sum needs L[i][0..j-1] which are computed in this same
//      row pass. Sequential in j. For row i: i sequential steps, each a
//      parallel dot of length j. Total sequential depth = F. 1000 steps of
//      ~1000-thread dots... ~F^2/2 * dot_launch = no, one BLOCK does it in
//      smem-less global sync per element — 5e5 syncthreads-heavy steps.
//      That's ~50-100ms for F=1000. Acceptable (perf shape is F=32!).
//      For F=32: G fits smem entirely (32x32), single-block Cholesky is
//      microseconds.
//   FINAL: two paths by F: (a) F <= 256: single block, G staged in dynamic
//      smem (256*256*8 = 512KB > 96KB... fp64 G is 512KB. fp32 smem = 256KB
//      still too big. F=128: 128*128*8 = 128KB — over 96KB; F=96: 72KB fp64
//      fits). Use fp32 smem G with fp64 accumulation in the dot products:
//      F=192: 192*192*4 = 144KB too big. F=150: 90KB fits (fp32).
//      Path (a) F <= 150 smem; path (b) F > 150: global-memory Cholesky,
//      single block, row-major recursion.
//   3. beta = L^{-T} L^{-1} b: two triangular solves, same block.
//
// Given perf shape F=32, n=32 — everything here is microsecond-scale. The
// correctness risk is CONDITIONING: X^T X in fp32 loses ~7 digits vs the
// 1e-2 tolerance — fine (double the Gram accumulation in fp64 for margin).
#include <cuda_runtime.h>
#include <math_constants.h>

// stage 1: G = X^T X (fp64 accumulate), b = X^T y — block per feature i,
// threads cooperatively compute row i of G (j >= i) and b[i]
__global__ void __launch_bounds__(256)
ols_gram_kernel(const float* __restrict__ X, const float* __restrict__ y,
                double* __restrict__ G, double* __restrict__ b,
                int n, int F) {
    int i = blockIdx.x;
    if (i >= F) return;
    int tid = threadIdx.x;
    // b[i] = sum_k X[k][i]*y[k]
    double pb = 0.0;
    for (int k = tid; k < n; k += blockDim.x) pb += (double)X[(size_t)k * F + i] * y[k];
    __shared__ double s_red[32];
    int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pb += __shfl_xor_sync(0xffffffffu, (double)pb, off);
    if (lane == 0) s_red[warp] = pb;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; w++) t += s_red[w];
        b[i] = t;
    }
    // G[i][j] for j = i..F-1: threads strided over j, each a dot over k
    for (int j = i + tid; j < F; j += blockDim.x) {
        double p = 0.0;
        for (int k = 0; k < n; k += 4) {
            // 4-way unrolled dot over n (column j vs column i of X, stride F)
            double s = 0.0;
            for (int kk = k; kk < min(k + 4, n); kk++)
                s += (double)X[(size_t)kk * F + i] * X[(size_t)kk * F + j];
            p += s;
        }
        G[(size_t)i * F + j] = p;
        G[(size_t)j * F + i] = p;   // symmetric mirror
    }
}

// stage 2+3: Cholesky of G (F x F, L in-place in the lower triangle) + two
// triangular solves -> beta. Single block; G in GLOBAL memory. Right-looking
// column-major Cholesky: per column j, (a) diagonal, (b) column below the
// diagonal, (c) rank-1 update of the trailing lower-triangle submatrix.
// Sequential in j (F steps); steps (b) and (c) parallel over 1024 threads.
// The sequential part per step is thread-0 scalar dots of length j — F=1000
// worst case ~5e5 scalar steps (~2-5 ms), perf shape F=32 trivial.
__global__ void __launch_bounds__(1024)
ols_cholesky_kernel(double* __restrict__ G, const double* __restrict__ b,
                    double* __restrict__ beta, int F) {
    int tid = threadIdx.x;
    // RIGHT-LOOKING Cholesky: step (c) of column j-1 already updated the
    // trailing submatrix, so steps (a)/(b) use G as-is — NO re-subtraction of
    // sum_k<j terms (that would double-correct and can drive pivots negative).
    for (int j = 0; j < F; j++) {
        // (a) diagonal L[j][j] = sqrt(G[j][j])  (G already updated)
        if (tid == 0) {
            G[(size_t)j * F + j] = sqrt(G[(size_t)j * F + j]);
        }
        __syncthreads();
        double ljj = G[(size_t)j * F + j];
        // (b) column L[i][j] = G[i][j] / L[j][j]  (G already updated)
        for (int i = j + 1 + tid; i < F; i += blockDim.x) {
            G[(size_t)i * F + j] = G[(size_t)i * F + j] / ljj;
        }
        __syncthreads();
        // (c) rank-1 update of trailing submatrix (lower triangle only):
        //     G[i][i2] -= L[i][j] * L[i2][j] for j < i2 <= i < F
        int m = F - j - 1;
        for (int idx = tid; idx < m * (m + 1) / 2; idx += blockDim.x) {
            // map idx -> (r, c) with c <= r over the m x m lower triangle
            int r = (int)((sqrt(8.0 * idx + 1.0) - 1.0) / 2.0);
            while (r * (r + 1) / 2 > idx) r--;
            while ((r + 1) * (r + 2) / 2 <= idx) r++;
            int c = idx - r * (r + 1) / 2;
            int i = j + 1 + r, i2 = j + 1 + c;
            G[(size_t)i * F + i2] -= G[(size_t)i * F + j] * G[(size_t)i2 * F + j];
        }
        __syncthreads();
    }
    // forward solve L z = b (beta as scratch), then back solve L^T beta = z
    for (int i = 0; i < F; i++) {
        if (tid == 0) {
            double s = b[i];
            for (int k = 0; k < i; k++) s -= G[(size_t)i * F + k] * beta[k];
            beta[i] = s / G[(size_t)i * F + i];
        }
        __syncthreads();
    }
    for (int i = F - 1; i >= 0; i--) {
        if (tid == 0) {
            double s = beta[i];
            for (int k = i + 1; k < F; k++) s -= G[(size_t)k * F + i] * beta[k];
            beta[i] = s / G[(size_t)i * F + i];
        }
        __syncthreads();
    }
}

__global__ void ols_f32_kernel(const double* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (float)src[i];
}

// x, y, beta are device pointers
extern "C" void solve(const float* x, const float* y, float* beta,
                      int n_samples, int n_features) {
    int F = n_features;
    // G/bd/betad cached across calls (workspace-caching pattern; at
    // 0.124 ms total the three per-call cudaMalloc/Free pairs are a
    // measurable fraction)
    static double* ws = nullptr;   // [G F*F | bd F | betad F]
    static size_t cap = 0;
    size_t need = ((size_t)F * F + 2 * F) * 8;
    if (cap < need) {
        if (ws) cudaFree(ws);
        cudaMalloc(&ws, need);
        cap = need;
    }
    double* G = ws;
    double* bd = ws + (size_t)F * F;
    double* betad = bd + F;
    ols_gram_kernel<<<F, 256>>>(x, y, G, bd, n_samples, F);
    ols_cholesky_kernel<<<1, 1024>>>(G, bd, betad, F);
    // downcast fp64 -> fp32 on device (direct memcpy of double bytes as float
    // would reinterpret bits — the classic dtype mismatch)
    ols_f32_kernel<<<(F + 127) / 128, 128>>>(betad, beta, F);
    cudaDeviceSynchronize();
}
