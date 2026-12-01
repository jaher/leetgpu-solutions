// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// GEGLU: output[i] = input[i] * gelu(input[i + halfN])
// gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
// Bulk + tail (T59): the float4 path ALWAYS runs over the first
// halfN/4*4 output elements. The gate-half loads (input[i]) and output
// stores stay float4-aligned for ANY halfN (they start at the 256B-aligned
// buffer base); the gelu-half reads (input[i + halfN]) are 16B-aligned
// only when halfN % 4 == 0, so for ragged halfN they fall back to scalar
// gathers INSIDE the same kernel (just those elements) — 2 of 3 memory
// streams stay vectorized instead of the whole problem dropping to the
// all-scalar kernel.
__global__ void geglu_bt_kernel(const float* __restrict__ input, float* __restrict__ output,
                                int halfN) {
    int half4 = halfN / 4;    // bulk float4 groups
    int rem = halfN & 3;      // ragged tail elements
    bool aligned = ((halfN & 3) == 0);
    const float4* in4 = (const float4*)input;
    float4* out4 = (float4*)output;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < half4) {
        float4 a = in4[i];  // gate half (aligned)
        float4 r;
        if (aligned) {
            float4 b = in4[i + half4];  // gelu half (aligned when halfN%4==0)
            r = make_float4(a.x * (0.5f * b.x * (1.0f + erff(b.x * 0.70710678118654752440f))),
                            a.y * (0.5f * b.y * (1.0f + erff(b.y * 0.70710678118654752440f))),
                            a.z * (0.5f * b.z * (1.0f + erff(b.z * 0.70710678118654752440f))),
                            a.w * (0.5f * b.w * (1.0f + erff(b.w * 0.70710678118654752440f))));
        } else {
            // ragged halfN: scalar gelu-half gathers (misaligned base),
            // vector gate loads and output stores kept
            int base = i * 4 + halfN;
            float bx = input[base], by = input[base + 1], bz = input[base + 2],
                  bw = input[base + 3];
            r = make_float4(a.x * (0.5f * bx * (1.0f + erff(bx * 0.70710678118654752440f))),
                            a.y * (0.5f * by * (1.0f + erff(by * 0.70710678118654752440f))),
                            a.z * (0.5f * bz * (1.0f + erff(bz * 0.70710678118654752440f))),
                            a.w * (0.5f * bw * (1.0f + erff(bw * 0.70710678118654752440f))));
        }
        out4[i] = r;
    } else if (i == half4 && rem > 0) {
        // ragged tail: at most 3 output elements, scalar, one extra thread
        for (int t = 0; t < rem; t++) {
            int idx = half4 * 4 + t;
            if (idx < halfN) {
                float x1 = input[idx];
                float x2 = input[idx + halfN];
                output[idx] = x1 * (0.5f * x2 * (1.0f + erff(x2 * 0.70710678118654752440f)));
            }
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    int groups = halfN / 4 + ((halfN & 3) ? 1 : 0);
    geglu_bt_kernel<<<(groups + 255) / 256, 256>>>(input, output, halfN);
    cudaDeviceSynchronize();
}
