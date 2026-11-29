# Transcript — RGB to Grayscale (LeetGPU #66, easy)

*Reconstructed from the session's harness output and git history (commit
f5cd184).*

## Goal

LeetGPU challenge 66: convert a packed RGB image (height·width·3 float32,
layout (H, W, 3)) to grayscale:

```
gray[i] = 0.299·R + 0.587·G + 0.114·B
```

Output height·width. Signature:

```c
extern "C" void solve(const float* input, float* output, int width, int height);
```

Out-of-place. Tolerance atol=1e-5, rtol=1e-5 (harness uses 1e-4/1e-5 to
absorb multiply-order differences vs. the double reference). Perf: 4096×5120.

## Design

One thread per pixel; base = 3·i, read three consecutive floats (coalesced
within a pixel, strided ×3 across threads — 3 uncoalesced-ish transactions
per warp, but each is contiguous so the HW splits them cleanly), weighted
sum. 256 threads/block over w·h pixels.

The coefficients 0.299/0.587/0.114 are the BT.601 luma weights; the channel
order is R, G, B (input[base+0] is R — the reference indexes
`rgb_image[:,:,0]` as R).

## Development

```
$ ./harness/test.sh rgb-to-grayscale
== rgb-to-grayscale
PASS
```

First try. Harness: shapes {1×1, 2×2, 4×4, 16×8, 255×129, 640×480, 4096×5120}
with uniform [0,255) channel values; CPU reference `0.299f*r + 0.587f*g +
0.114f*b` in float (matching the kernel's float math order for exactness at
1e-5).

## Verification

```
$ ./harness/test.sh rgb-to-grayscale
== rgb-to-grayscale
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- The ×3 stride per pixel is the memory pattern worth noticing: each warp
  touches 3×128-byte lines per 32 pixels. A float3 vectorized load (or
  transposing the layout) would be the optimization if this were perf-bound;
  at 20M pixels it's a small fraction of a millisecond on the GB10.
- Weight order (R=0.299, G=0.587, B=0.114) is easy to rot; green dominates.
  The harness's random channels make a swapped-weights bug obvious (a
  uniform image would hide it).

## Vectorization round — evaluated and REJECTED (audit 2026-11-29)

- **Attempted**: 4-pixel float4 path (3 float4 loads + 1 float4 store per thread,
  gated on `total % 4 == 0` + 16B alignment).
- **Bench** (32M pixels, 384 MB read + 128 MB write, 50 iters): scalar **2.214 ms**
  (242 GB/s) vs float4 **2.845 ms** (189 GB/s) — float4 is **0.78x (slower)**.
- **Why**: the (H,W,3) pixel layout means each float4 load spans a pixel boundary —
  two of every three loads are misaligned relative to 16B sectors, so the hardware
  splits them; the scalar path's 3 consecutive 4B loads coalesce perfectly across the
  warp and already sit at DRAM streaming peak (242 GB/s).
- **Decision**: kept scalar. The vectorized-I/O bar's "where the data layout allows it"
  clause applies: this layout does not allow a beneficial float4 path, and the reason
  is documented here per the bar. (A SoA input would vectorize, but the problem fixes
  the interleaved layout.)
- **Checklist**: vectorized I/O — evaluated, rejected with measured reason ✓; coalescing ✓;
  smem/shuffles/tensor cores n/a.
