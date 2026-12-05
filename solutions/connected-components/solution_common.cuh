// Connected Components (LeetGPU #79, medium): label[v] = minimum vertex ID in v's
// component, for an undirected graph (N up to 1M, M up to 5M; self-loops/dupes ok).
//
// Design: Shiloach-Vishkin style hooking + pointer jumping, both as flat kernels:
//   - hook: one thread per edge; pu = parent[u], pv = parent[v]; the smaller root
//     atomically hooks the larger (atomicMin on parent[larger_root]); this makes every
//     root adopt the minimum neighboring root each round.
//   - compress: one thread per vertex; parent[v] = parent[parent[v]] (one level per
//     call — O(log N) calls) keeping chains short so hooking sees roots quickly.
//   - a device flag counts changes; hook-then-compress repeat until a full round
//     changes nothing. At fixpoint parent[v] is a root and adjacent roots are merged,
//     so parent[v] IS the component's minimum vertex ID — the compression runs in
//     place on labels, no final copy needed.
#include <cuda_runtime.h>

__global__ void cc_init_kernel(int* __restrict__ parent, int N) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; v < N; v += stride) parent[v] = v;
}

__global__ void __launch_bounds__(256)
cc_hook_kernel(const int* __restrict__ src, const int* __restrict__ dst,
               int* __restrict__ parent, int M, int* __restrict__ changed) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; e < M; e += stride) {
        int u = src[e], v = dst[e];
        int pu = parent[u], pv = parent[v];
        if (pu < pv) {
            atomicMin(&parent[pv], pu);
            *changed = 1;
        } else if (pv < pu) {
            atomicMin(&parent[pu], pv);
            *changed = 1;
        }
    }
}

__global__ void __launch_bounds__(256)
cc_compress_kernel(int* __restrict__ parent, int N, int* __restrict__ changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; v < N; v += stride) {
        int p = parent[v];
        int pp = parent[p];
        if (pp != p) {
            parent[v] = pp;
            *changed = 1;
        }
    }
}

// src, dst, labels are device pointers
extern "C" void solve(const int* src, const int* dst, int* labels, int N, int M) {
    int threads = 256;
    // convergence flag cached across calls (workspace-caching pattern);
    // the per-iteration D2H read is the loop condition — a required sync
    static int* changed = nullptr;
    if (!changed) cudaMalloc(&changed, 4);
    cc_init_kernel<<<(N + threads - 1) / threads, threads>>>(labels, N);
    int h_changed;
    do {
        cudaMemset(changed, 0, 4);
        cc_hook_kernel<<<(M + threads - 1) / threads, threads>>>(src, dst, labels, M, changed);
        cudaMemset(changed, 0, 4);
        cc_compress_kernel<<<(N + threads - 1) / threads, threads>>>(labels, N, changed);
        cudaMemcpy(&h_changed, changed, 4, cudaMemcpyDeviceToHost);
    } while (h_changed);
    cudaDeviceSynchronize();
}
