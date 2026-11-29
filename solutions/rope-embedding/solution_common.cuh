// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// RoPE embedding (LeetGPU #61): rotate_half form.
//   x1 = Q[:, :D/2], x2 = Q[:, D/2:]
//   rotated = [-x2, x1]
//   output = Q * cos + rotated * sin
// cos/sin tables are (M, D) and already half-duplicated by the caller
// (table[:, D/2:] = table[:, :D/2]).
// Perf: M=1M rows, D=128 — pure elementwise, 4 in + 1 out streams.
// Design (variant bench in transcript.md): float4 loads where D%4==0 and
// the row base is 16B aligned (D=128 -> always), grid-stride over rows.
__global__ void rope_float4_kernel(const float4* Q, const float4* C, const float4* S,
                                   float4* O, int M, int D4) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; row < M; row += stride) {
        const float4* q = Q + (size_t)row * D4;
        const float4* c = C + (size_t)row * D4;
        const float4* s = S + (size_t)row * D4;
        float4* o = O + (size_t)row * D4;
        int half = D4 / 2;
        // first half: out[i] = q[i]*c[i] - q[i+half]*s[i]
        // second half: out[i] = q[i]*c[i] + q[i-half]*s[i]
        for (int i = 0; i < half; i++) {
            float4 qi = q[i], ci = c[i], si = s[i];
            float4 qh = q[i + half];
            o[i] = make_float4(qi.x * ci.x - qh.x * si.x, qi.y * ci.y - qh.y * si.y,
                               qi.z * ci.z - qh.z * si.z, qi.w * ci.w - qh.w * si.w);
            float4 qj = q[i + half], cj = c[i + half], sj = s[i + half];
            float4 ql = q[i];
            o[i + half] = make_float4(qj.x * cj.x + ql.x * sj.x, qj.y * cj.y + ql.y * sj.y,
                                      qj.z * cj.z + ql.z * sj.z, qj.w * cj.w + ql.w * sj.w);
        }
    }
}

__global__ void rope_scalar_kernel(const float* Q, const float* C, const float* S, float* O,
                                   int M, int D) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; row < M; row += stride) {
        const float* q = Q + (size_t)row * D;
        const float* c = C + (size_t)row * D;
        const float* s = S + (size_t)row * D;
        float* o = O + (size_t)row * D;
        int half = D / 2;
        for (int i = 0; i < half; i++) {
            o[i] = q[i] * c[i] - q[i + half] * s[i];
            o[i + half] = q[i + half] * c[i + half] + q[i] * s[i + half];
        }
    }
}

// Q, cos, sin, output are device pointers
extern "C" void solve(const float* Q, const float* cos, const float* sin, float* output, int M,
                      int D) {
    // float4 path requires D % 8 == 0 so each half is a whole number of
    // float4s (D4 >= 2); D=4 rows are a single float4 and must go scalar.
    if (D % 8 == 0) {
        int D4 = D / 4;
        int blocks = (M + 255) / 256;
        if (blocks > 1024) blocks = 1024;
        rope_float4_kernel<<<blocks, 256>>>((const float4*)Q, (const float4*)cos,
                                            (const float4*)sin, (float4*)output, M, D4);
    } else {
        int blocks = (M + 255) / 256;
        if (blocks > 1024) blocks = 1024;
        rope_scalar_kernel<<<blocks, 256>>>(Q, cos, sin, output, M, D);
    }
    cudaDeviceSynchronize();
}
