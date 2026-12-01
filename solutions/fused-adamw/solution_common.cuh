// Fused AdamW step (LeetGPU #127, medium): one in-place update of params/m/v from
// grad. Perf shape N=16,777,216 (4 x 64 MB touched; 448 MB total traffic).
//
// Design: single float4 kernel; the bias corrections 1-beta^t are computed once on
// the host (powf) and passed as scalars, so the kernel is pure streaming:
//   theta = theta*(1-lr*wd)            (decoupled decay, pre-update value first)
//   m     = b1*m + (1-b1)*g
//   v     = b2*v + (1-b2)*g*g
//   theta = theta - lr * (m/bc1) / (sqrtf(v/bc2) + eps)
// Bulk + tail (T59): the float4 path ALWAYS runs over the first N/4*4
// elements; when N % 4 != 0 a tiny tail kernel updates the remaining <4
// elements (3 loads + 3 stores each) — the all-or-nothing `if (N % 4 == 0)`
// gate is gone (a few leftover elements never downgrade the whole array to
// scalar).
#include <cuda_runtime.h>

__global__ void __launch_bounds__(256)
adamw_f4_kernel(float4* __restrict__ params, const float4* __restrict__ grad,
                float4* __restrict__ m, float4* __restrict__ v, int n4,
                float lr, float b1, float b2, float eps, float wd,
                float bc1, float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float c1 = 1.0f - b1, c2 = 1.0f - b2;
    for (; i < n4; i += stride) {
        float4 p = params[i], g = grad[i], mm = m[i], vv = v[i];
        p.x *= 1.0f - lr * wd; p.y *= 1.0f - lr * wd;
        p.z *= 1.0f - lr * wd; p.w *= 1.0f - lr * wd;
        float4 mn, vn;
        mn.x = b1 * mm.x + c1 * g.x; mn.y = b1 * mm.y + c1 * g.y;
        mn.z = b1 * mm.z + c1 * g.z; mn.w = b1 * mm.w + c1 * g.w;
        vn.x = b2 * vv.x + c2 * g.x * g.x; vn.y = b2 * vv.y + c2 * g.y * g.y;
        vn.z = b2 * vv.z + c2 * g.z * g.z; vn.w = b2 * vv.w + c2 * g.w * g.w;
        float s1 = lr * (mn.x / bc1) / (sqrtf(vn.x / bc2) + eps);
        float s2 = lr * (mn.y / bc1) / (sqrtf(vn.y / bc2) + eps);
        float s3 = lr * (mn.z / bc1) / (sqrtf(vn.z / bc2) + eps);
        float s4 = lr * (mn.w / bc1) / (sqrtf(vn.w / bc2) + eps);
        params[i] = { p.x - s1, p.y - s2, p.z - s3, p.w - s4 };
        m[i] = mn;
        v[i] = vn;
    }
}

__global__ void __launch_bounds__(256)
adamw_kernel(float* __restrict__ params, const float* __restrict__ grad,
             float* __restrict__ m, float* __restrict__ v, int N,
             float lr, float b1, float b2, float eps, float wd,
             float bc1, float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float c1 = 1.0f - b1, c2 = 1.0f - b2;
    for (; i < N; i += stride) {
        float p = params[i] * (1.0f - lr * wd);
        float g = grad[i];
        float mn = b1 * m[i] + c1 * g;
        float vn = b2 * v[i] + c2 * g * g;
        params[i] = p - lr * (mn / bc1) / (sqrtf(vn / bc2) + eps);
        m[i] = mn;
        v[i] = vn;
    }
}

// scalar tail: at most 3 elements
__global__ void __launch_bounds__(4)
adamw_tail_kernel(float* __restrict__ params, const float* __restrict__ grad,
                  float* __restrict__ m, float* __restrict__ v, int n4, int N,
                  float lr, float b1, float b2, float eps, float wd,
                  float bc1, float bc2) {
    int i = n4 * 4 + threadIdx.x;
    if (i < N) {
        float p = params[i] * (1.0f - lr * wd);
        float g = grad[i];
        float mn = b1 * m[i] + (1.0f - b1) * g;
        float vn = b2 * v[i] + (1.0f - b2) * g * g;
        params[i] = p - lr * (mn / bc1) / (sqrtf(vn / bc2) + eps);
        m[i] = mn;
        v[i] = vn;
    }
}

// params, grad, m, v are device pointers
extern "C" void solve(float* params, const float* grad, float* m, float* v, int N, float lr,
                      float beta1, float beta2, float eps, float weight_decay, int t) {
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    int threads = 256;
    int n4 = N / 4;
    adamw_f4_kernel<<<(n4 + threads - 1) / threads, threads>>>(
        (float4*)params, (const float4*)grad, (float4*)m, (float4*)v, n4,
        lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    int rem = N - n4 * 4;
    if (rem > 0)
        adamw_tail_kernel<<<1, 4>>>(params, grad, m, v, n4, N, lr, beta1, beta2, eps,
                                    weight_decay, bc1, bc2);
    cudaDeviceSynchronize();
}
