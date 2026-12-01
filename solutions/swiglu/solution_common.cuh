// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// SwiGLU: output[i] = silu(input[i]) * input[i + halfN], silu(x) = x * sigmoid(x).
// input has N elements (N even), output N/2.
// Bulk + tail (T59): the float4 path ALWAYS runs over the first
// halfN/4*4 output elements. The silu-half loads (input[i]) and output
// stores stay 16B-aligned for ANY halfN (they start at the buffer base);
// the multiply-half reads (input[i + halfN]) are 16B-aligned only when
// halfN % 4 == 0, so for ragged halfN they fall back to scalar gathers
// INSIDE the same kernel (just those elements) — 2 of 3 memory streams
// stay vectorized instead of the whole problem dropping to the
// all-scalar kernel.
__global__ void swiglu_bt_kernel(const float* __restrict__ input, float* __restrict__ output,
                                 int halfN) {
    int half4 = halfN / 4;    // bulk float4 groups
    int rem = halfN & 3;      // ragged tail elements
    bool aligned = ((halfN & 3) == 0);
    const float4* in4 = (const float4*)input;
    float4* out4 = (float4*)output;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < half4) {
        float4 a = in4[i];  // silu half (aligned)
        float4 r;
        if (aligned) {
            float4 b = in4[i + half4];  // multiply half (aligned when halfN%4==0)
            r = make_float4(a.x / (1.0f + expf(-a.x)) * b.x,
                            a.y / (1.0f + expf(-a.y)) * b.y,
                            a.z / (1.0f + expf(-a.z)) * b.z,
                            a.w / (1.0f + expf(-a.w)) * b.w);
        } else {
            // ragged halfN: scalar multiply-half gathers (misaligned base),
            // vector silu-half loads and output stores kept
            int base = i * 4 + halfN;
            float bx = input[base], by = input[base + 1], bz = input[base + 2],
                  bw = input[base + 3];
            r = make_float4(a.x / (1.0f + expf(-a.x)) * bx,
                            a.y / (1.0f + expf(-a.y)) * by,
                            a.z / (1.0f + expf(-a.z)) * bz,
                            a.w / (1.0f + expf(-a.w)) * bw);
        }
        out4[i] = r;
    } else if (i == half4 && rem > 0) {
        // ragged tail: at most 3 output elements, scalar, one extra thread
        for (int t = 0; t < rem; t++) {
            int idx = half4 * 4 + t;
            if (idx < halfN) {
                float x1 = input[idx];
                float x2 = input[idx + halfN];
                output[idx] = x1 / (1.0f + expf(-x1)) * x2;
            }
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    int groups = halfN / 4 + ((halfN & 3) ? 1 : 0);
    swiglu_bt_kernel<<<(groups + 255) / 256, 256>>>(input, output, halfN);
    cudaDeviceSynchronize();
}
