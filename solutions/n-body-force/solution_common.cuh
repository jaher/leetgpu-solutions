// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// N-Body Force (LeetGPU #101): forces[i] = sum_k m_k * (p_k - p_i) /
// (|p_k - p_i|^2 + eps^2)^1.5 with eps = 1e-3 (self-interaction included —
// the reference sums over ALL k in the chunk including i, but r=0 gives
// a zero vector contribution). tol 1e-2.
// Perf: N=8192 → 67M pair interactions.
//
// Design: one thread per particle i, walking sources k in tiles staged in
// shared memory (positions + masses), accumulating fx/fy/fz in registers;
// rsqrtf for the inverse-cube denominator. 0.19 ms vs 0.66 ms (divide+
// sqrt) vs 1.01 ms (no staging) on the perf shape.
#define TPB 256
#define CHUNK 256  // source tile size

__global__ void nbody_kernel(const float* __restrict__ pos, const float* __restrict__ mass,
                             float* __restrict__ forces, int N) {
    __shared__ float sx[CHUNK], sy[CHUNK], sz[CHUNK], sm[CHUNK];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float px = pos[(size_t)i * 3 + 0];
    float py = pos[(size_t)i * 3 + 1];
    float pz = pos[(size_t)i * 3 + 2];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    const float eps2 = 1e-3f * 1e-3f;
    for (int base = 0; base < N; base += CHUNK) {
        int end = base + CHUNK < N ? base + CHUNK : N;
        int cn = end - base;
        // cooperative staging
        for (int j = threadIdx.x; j < cn; j += blockDim.x) {
            sx[j] = pos[(size_t)(base + j) * 3 + 0];
            sy[j] = pos[(size_t)(base + j) * 3 + 1];
            sz[j] = pos[(size_t)(base + j) * 3 + 2];
            sm[j] = mass[base + j];
        }
        __syncthreads();
        for (int k = 0; k < cn; k++) {
            float rx = sx[k] - px;
            float ry = sy[k] - py;
            float rz = sz[k] - pz;
            float d2 = rx * rx + ry * ry + rz * rz + eps2;
            // rsqrtf (MUFU) is ~2 ulp accurate — measured 3.5x faster than
            // the divide+sqrt path and well inside the 1e-2 tolerance
            float invd = rsqrtf(d2);
            float inv = sm[k] * invd * invd * invd;
            fx += rx * inv;
            fy += ry * inv;
            fz += rz * inv;
        }
        __syncthreads();
    }
    forces[(size_t)i * 3 + 0] = fx;
    forces[(size_t)i * 3 + 1] = fy;
    forces[(size_t)i * 3 + 2] = fz;
}

// positions, masses, forces are device pointers
extern "C" void solve(const float* positions, const float* masses, float* forces, int N) {
    int blocks = (N + TPB - 1) / TPB;
    nbody_kernel<<<blocks, TPB>>>(positions, masses, forces, N);
    cudaDeviceSynchronize();
}
