// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Parallel Merge (LeetGPU #71): merge two sorted arrays A(M), B(N) into
// sorted C(M+N). Exact (atol=rtol=0). Perf: M=N=25M.
//
// Design: co-rank partitioning. Each of the P blocks handles an equal slice
// of the output; for slice [k, k+chunk) a binary search finds how many
// elements come from A (co-rank j) — the classic stable-merge partition —
// then the block merges its A-slice and B-slice serially in registers via
// a simple two-pointer walk. This is O(log M) search + O(chunk) merge per
// block, fully parallel, deterministic (ties: A before B — matches
// torch.sort's stable behavior on the concatenated array? torch.sort
// default is NOT stable, but for equal values from different arrays the
// merged VALUES are identical either way — the comparison is on values
// only, so tie order doesn't matter for correctness here).
__device__ int co_rank(int k, const float* A, int M, const float* B, int N) {
    // find j = number of A elements in C[0..k), i = k - j
    int lo = max(0, k - N);
    int hi = min(k, M);
    while (lo < hi) {
        int j = (lo + hi) / 2;
        int i = k - j;
        if (j < M && i > 0 && A[j] < B[i - 1]) {
            lo = j + 1;  // A[j] too small: take more from A
        } else if (j > 0 && i < N && B[i] < A[j - 1]) {
            hi = j;  // B[i] too small: take fewer from A
        } else {
            return j;
        }
    }
    return lo;
}

__global__ void merge_kernel(const float* A, const float* B, float* C, int M, int N,
                             long long chunk) {
    long long total = (long long)M + N;
    long long k0 = (long long)blockIdx.x * chunk;
    if (k0 >= total) return;
    long long k1 = min(k0 + chunk, total);

    int ja = co_rank((int)k0, A, M, B, N);
    int jb = (int)k0 - ja;
    int ia = ja, ib = jb;

    long long out = k0;
    while (out < k1) {
        if (ia < M && (ib >= N || A[ia] <= B[ib])) {
            C[out++] = A[ia++];
        } else {
            C[out++] = B[ib++];
        }
    }
}

// A, B, C are device pointers
extern "C" void solve(const float* A, const float* B, float* C, int M, int N) {
    long long total = (long long)M + N;
    // round-14 sweep: 1024 one-thread blocks was ~0.2% occupancy — the
    // merge is memory-bound streaming, so raise the block count to fill
    // the GPU (each block still merges its chunk serially via co_rank).
    long long chunk = (total + 65535) / 65536;  // ~65536 blocks
    if (chunk < 1) chunk = 1;
    long long nblocks = (total + chunk - 1) / chunk;
    merge_kernel<<<(int)nblocks, 1>>>(A, B, C, M, N, chunk);
    cudaDeviceSynchronize();
}
