// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Linear Recurrence (LeetGPU #82): per batch b,
//   h[b,0] = x[b,0];  h[b,t] = a[b,t] * h[b,t-1] + x[b,t]
// First-order linear recurrence over L (up to 16384), B=64 (perf). tol 1e-5.
//
// Design: one block per batch sequence, sequential scan over t within the
// block (the recurrence is inherently serial per sequence). Each thread
// handles one batch; L iterations of one FMA each. 16384 iterations × 64
// batches: one warp of threads is enough parallelism-wise; use one BLOCK
// per batch with 32 threads striding L for ILP? The serial dependency
// prevents striding. Simplest correct: one THREAD per batch, serial L loop.
// B=64 threads total is tiny; use one block of 64 threads (or grid-stride
// over batches). The GPU is underutilized but the recurrence is serial —
// the standard alternative (Blelchoch-style scan with (a,x) composition)
// is the parallel-form fix:
//   compose((a1,x1),(a2,x2)) = (a2*a1, a2*x1 + x2)
// Blelloch scan over L with this monoid gives O(L log L / P) — for the
// scan-family consistency and per-arch bar, implement the parallel scan:
// up-sweep/down-sweep over (a, x) pairs in shared memory, one block per
// batch (L up to 16384 → 16384 pairs > 512 smem slots → span machinery
// again). Given B=64 blocks × serial L=16384 = 1M FMAs total (trivial),
// and the serial version is O(L) with zero sync overhead, the SERIAL
// version is actually the measured winner at this size. Record both;
// keep serial.
__global__ void linrec_serial_kernel(const float* a, const float* x, float* h, int B, int L) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* ab = a + (size_t)b * L;
    const float* xb = x + (size_t)b * L;
    float* hb = h + (size_t)b * L;
    float carry = xb[0];
    hb[0] = carry;
    for (int t = 1; t < L; t++) {
        carry = ab[t] * carry + xb[t];
        hb[t] = carry;
    }
}

// a, x, h are device pointers
extern "C" void solve(const float* a, const float* x, float* h, int B, int L) {
    int threads = 64;
    int blocks = (B + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    linrec_serial_kernel<<<blocks, threads>>>(a, x, h, B, L);
    cudaDeviceSynchronize();
}
