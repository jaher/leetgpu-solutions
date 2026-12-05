// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>
#include <vector>

// ViT Patch Embedding (LeetGPU #118): extract non-overlapping P×P patches
// as (B, N, C·P·P) tokens, project with W (D, C·P·P) + bias, prepend the
// CLS token row, and add pos_embed (N+1, D). images (B, C, H, W).
// tol 1e-4. Perf: B=64, C=3, H=W=224, P=16, D=768 (N=196, K=768).
//
// Design: kernel 1 extracts patches into a (B*N, K) row-major buffer
// (one thread per output element); kernel 2 is the register-blocked GEMM
// (64x64 tiles, 4x4/thread) with a bias epilogue; kernel 3 adds
// pos_embed, writing the CLS row from cls_token.
#define TILE 64
#define RB 4
#define KD 16

__global__ void extract_patches_kernel(const float* __restrict__ images,
                                       float* __restrict__ patches, int B, int C, int H, int W,
                                       int P, int gh, int gw) {
    long long K = (long long)C * P * P;
    long long N = (long long)gh * gw;
    long long total = (long long)B * N * K;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
    int pw = (int)(i % P);
    int ph = (int)((i / P) % P);
    int c = (int)((i / (P * P)) % C);
    long long bn = i / ((long long)C * P * P);
    int n = (int)(bn % N);
    int b = (int)(bn / N);
    int phh = n / gw;
    int pww = n % gw;
    float v = images[(((size_t)b * C + c) * H + (size_t)phh * P + ph) * W + (size_t)pww * P + pw];
    patches[i] = v;
    }
}

__global__ void gemm_bias_kernel(const float* __restrict__ A, const float* __restrict__ Wt,
                                 const float* __restrict__ bias, float* __restrict__ Cbuf, int M,
                                 int N, int K) {
    // C[M,N] = A[M,K] · W^T[N,K] + bias[N]; Wt access: W[d, k] = Wt[d*K+k]
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row0 = blockIdx.x * TILE + ty * RB;
    int col0 = blockIdx.y * TILE + tx * RB;
    float acc[RB][RB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < RB; j++) acc[i][j] = 0.0f;
    int num_k = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_k; t++) {
        int kbase = t * TILE;
        for (int i = 0; i < RB; i++) {
            int r = row0 + i;
            for (int j = 0; j < RB; j++) {
                int c = kbase + tx * RB + j;
                As[ty * RB + i][tx * RB + j] = (r < M && c < K) ? A[(size_t)r * K + c] : 0.0f;
            }
        }
        for (int i = 0; i < RB; i++) {
            int r2 = kbase + ty * RB + i;
            for (int j = 0; j < RB; j++) {
                int c2 = col0 + j;
                // B[k, n] = W[n, k] = Wt[c2 * K + r2]
                Bs[ty * RB + i][tx * RB + j] =
                    (r2 < K && c2 < N) ? Wt[(size_t)c2 * K + r2] : 0.0f;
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
            if (c < N) Cbuf[(size_t)r * N + c] = acc[i][j] + bias[c];
        }
    }
}

// output (B, N+1, D): row 0 = cls + pos[0]; row n+1 = tokens[n] + pos[n+1]
__global__ void finalize_kernel(const float* __restrict__ tokens, const float* __restrict__ cls,
                                const float* __restrict__ pos, float* __restrict__ output, int B,
                                int N, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * (N + 1) * D;
    if (i >= total) return;
    int d = (int)(i % D);
    long long bn = i / D;
    int n = (int)(bn % (N + 1));
    int b = (int)(bn / (N + 1));
    float tok;
    if (n == 0) {
        tok = cls[d];
    } else {
        tok = tokens[((size_t)b * N + (n - 1)) * D + d];
    }
    output[i] = tok + pos[(size_t)n * D + d];
}

// images, patch_weight, patch_bias, cls_token, pos_embed, output are
// device pointers
extern "C" void solve(const float* images, const float* patch_weight, const float* patch_bias,
                      const float* cls_token, const float* pos_embed, float* output, int B, int C,
                      int H, int W, int P, int D) {
    int gh = H / P, gw = W / P;
    long long N = (long long)gh * gw;
    long long K = (long long)C * P * P;
    size_t npatch = (size_t)B * N * K;
    // patch/token buffers cached across calls (workspace-caching pattern;
    // at 0.734 ms total the two per-call cudaMalloc/Free pairs are a
    // measurable fraction)
    static float* patches = nullptr;
    static float* tokens = nullptr;
    static size_t pcap = 0, tcap = 0;
    size_t pneed = npatch * sizeof(float);
    if (pcap < pneed) {
        if (patches) cudaFree(patches);
        cudaMalloc(&patches, pneed);
        pcap = pneed;
    }
    size_t tneed = (size_t)B * N * D * sizeof(float);
    if (tcap < tneed) {
        if (tokens) cudaFree(tokens);
        cudaMalloc(&tokens, tneed);
        tcap = tneed;
    }
    {
        long long total = npatch;
        unsigned g = (unsigned)((total + 255) / 256);
        if (g > 65535) g = 65535;  // kernel grid-strides past the cap
        extract_patches_kernel<<<g, 256>>>(images, patches, B, C, H, W, P, gh, gw);
    }
    {
        dim3 grid((unsigned)((B * N + TILE - 1) / TILE), (unsigned)((D + TILE - 1) / TILE));
        dim3 block(TILE / RB, TILE / RB);
        gemm_bias_kernel<<<grid, block>>>(patches, patch_weight, patch_bias, tokens,
                                          (int)(B * N), D, (int)K);
    }
    {
        long long total = (long long)B * (N + 1) * D;
        dim3 g((unsigned)((total + 255) / 256));
        finalize_kernel<<<g, 256>>>(tokens, cls_token, pos_embed, output, B, (int)N, D);
    }
    cudaDeviceSynchronize();
}
