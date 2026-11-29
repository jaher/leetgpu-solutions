// Multi-agent flocking simulation (boids), one step (LeetGPU #14, hard): for
// each agent, average the velocities of neighbors within radius r=5.0
// (strict <, excluding self), blend velocity toward the average with
// alpha=0.05, advance position by the new velocity. O(N^2) neighbor scan;
// perf shape N=10,000 (1e8 distance evals — the whole problem).
//
// Design: one kernel, thread per agent, straight O(N) scan of the agents
// array (float4 loads: agents[j] is [x, y, vx, vy] — 16B aligned since the
// base is cudaMalloc-aligned and 4 floats per agent). Neighbor test uses the
// squared radius (25.0f) — strict < preserves the statement's sqrt form
// (both are exact for r=5: sqrt is monotone and 25.0f is exact). Velocity
// averaging in fp32 with j-ascending summation order to match a scalar
// reference; the alpha blend is a single FMA-pair. The output buffer is
// agents_next (agents must NOT be overwritten mid-kernel — all threads read
// the same input snapshot).
#include <cuda_runtime.h>

#define BoidsR2 25.0f
#define BoidsAlpha 0.05f

__global__ void __launch_bounds__(256)
boids_step_kernel(const float* __restrict__ agents, float* __restrict__ agents_next,
                  int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4* a4 = (const float4*)agents;
    float4 me = a4[i];
    float sx = 0.0f, sy = 0.0f;
    int cnt = 0;
    for (int j = 0; j < n; j++) {
        if (j == i) continue;
        float4 o = a4[j];
        float ddx = me.x - o.x, ddy = me.y - o.y;
        float d2 = ddx * ddx + ddy * ddy;
        if (d2 < BoidsR2) {
            sx += o.z;
            sy += o.w;
            cnt++;
        }
    }
    float avx, avy;
    if (cnt > 0) {
        avx = sx / (float)cnt;
        avy = sy / (float)cnt;
    } else {
        avx = me.z;
        avy = me.w;
    }
    float nvx = me.z + BoidsAlpha * (avx - me.z);
    float nvy = me.w + BoidsAlpha * (avy - me.w);
    float4 out = make_float4(me.x + nvx, me.y + nvy, nvx, nvy);
    float4* o4 = (float4*)agents_next;
    o4[i] = out;
}

// agents, agents_next are device pointers (4*N floats each)
extern "C" void solve(const float* agents, float* agents_next, int n) {
    boids_step_kernel<<<(n + 255) / 256, 256>>>(agents, agents_next, n);
    cudaDeviceSynchronize();
}
