// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Reverse the array in place.
// Bulk + tail (T59): thread i (i in [0, n4), n4 = N/4) owns the four
// position pairs (4i+c, N-1-4i-c) whose smaller side is 4i+c — every
// position belongs to exactly one pair, so each position is written by
// exactly one thread (race-free; both sides of a pair are read before
// either is written). Bulk (N % 4 == 0): both sides are aligned float4
// loads/stores — mirror block n4-1-i receives the components reversed.
// When N % 4 != 0 the partners of a thread span two blocks, so those
// threads fall back to scalar loads/stores for just the active pairs —
// the all-or-nothing `if (N % 4 == 0)` gate is gone (a few leftover
// elements never downgrade the whole array to scalar).
__global__ void reverse_f4_kernel(float* __restrict__ v, int n4, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4 || 8 * i >= N - 1) return;  // i >= n4, or all pairs inactive
    const float4 a = *(const float4*)(v + 4 * i);
    const float mine[4] = {a.x, a.y, a.z, a.w};
    if ((N & 3) == 0) {
        // bulk: all four pairs of every non-idle thread are active and the
        // partners land in mirror block n4-1-i, components reversed —
        // aligned float4 load + two aligned float4 stores
        const float4 b = *(const float4*)(v + 4 * (n4 - 1 - i));
        *(float4*)(v + 4 * (n4 - 1 - i)) = make_float4(mine[3], mine[2], mine[1], mine[0]);
        *(float4*)(v + 4 * i) = make_float4(b.w, b.z, b.y, b.x);
        return;
    }
    // ragged N (or center-straddling thread): scalar path for the active
    // pairs only (inactive components stay untouched — their writers are
    // the threads that own them as the smaller side)
    for (int c = 0; c < 4; c++) {
        int q = 4 * i + c;
        int p = N - 1 - q;
        if (q >= p) continue;
        float m = mine[c];
        float o = v[p];
        v[q] = o;
        v[p] = m;
    }
}

// scalar path: only for N < 8, where a float4 block would pair with
// itself; thread i swaps (i, N-1-i)
__global__ void reverse_array(float* __restrict__ input, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = N - 1 - i;
    if (i < j) {
        float t = input[i];
        input[i] = input[j];
        input[j] = t;
    }
}

// input is device pointer
extern "C" void solve(float* input, int N) {
    int n4 = N / 4;
    if (n4 >= 2) {
        reverse_f4_kernel<<<(n4 + 255) / 256, 256>>>(input, n4, N);
    } else {
        // N < 8: one float4 block would pair with itself — plain scalar
        reverse_array<<<(N + 255) / 256, 256>>>(input, N);
    }
    cudaDeviceSynchronize();
}
