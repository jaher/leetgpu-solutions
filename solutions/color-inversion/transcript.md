# Transcript — Color Inversion (LeetGPU #7, easy)

*Reconstructed from the session's harness output and git history (commit
70e325b).*

## Goal

LeetGPU challenge 7: invert an RGBA/BGRA uint8 image **in place** — for each
pixel, `RGB ← 255 − RGB`, alpha byte untouched. Buffer is
`height*width*4` bytes; signature:

```c
extern "C" void solve(unsigned char* image, int width, int height);
```

In-place (marked "inout" upstream). Tolerance atol=rtol=1e-5 (integer data →
exact equality expected).

## Design

One thread per pixel (not per byte): thread i owns bytes `4i..4i+3` and
inverts the first three. 256 threads/block, grid `(w*h+255)/256`. The alpha
skip is the only subtlety — inverting all four bytes fails the test.

Note the upstream signature is `unsigned char*` (ctypes `c_ubyte`) while the
starter says `unsigned char* image` — same thing. One thread per pixel also
avoids the divergence a per-byte kernel would have (every 4th thread doing
nothing).

## Development

```
$ ./harness/test.sh color-inversion
== color-inversion
PASS
```

First try. The harness fills the buffer with random bytes (mt19937), builds
the expected output on the CPU (`255 - x` for channels 0–2, passthrough for
channel 3), runs solve, downloads, and compares byte-for-byte. Shapes: 1×1,
1×2, 2×2, 1×3, 4×4, 3×5, 64×64, 64×32, 257×131, 4096×5120 — including odd
sizes (257×131) for the tail guard.

## Verification

```
$ ./harness/test.sh color-inversion
== color-inversion
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- "inout" changes the contract: the harness snapshot for the reference must
  be taken *before* `solve` runs (it is — the CPU reference is built from a
  host copy made before the launch). A solution that assumed it could re-read
  the pristine input afterwards would still work here since the reference
  never touches the device buffer.
- `255 - x` on uint8 is exact; there is no rounding or tolerance subtlety.
- One-thread-per-pixel vs. one-thread-per-byte: per-byte would need
  `if (i % 4 != 3)` divergence; per-pixel keeps threads uniform and does
  3 bytes of work each — the better shape even for this trivial task.

## Vectorization round (audit 2026-11-29)

- **Before**: one thread per pixel, 4 separate byte loads/stores (4-byte touched per
  thread, 3 modified).
- **After**: `uint4` path — 16 bytes (4 pixels) per load/store with in-register channel
  masking (`(v & 0xFF000000) | (~v & 0x00FFFFFF)` keeps alpha, inverts RGB), gated on
  `npix % 4 == 0` and 16B pointer alignment; scalar fallback otherwise.
- **Bench** (32M pixels, 128 MB in-place traffic, 50 iters): byte-path **1.755 ms**
  (153 GB/s) → uint4 **1.217 ms** (221 GB/s) — **1.44x**. The byte path was NOT at DRAM
  peak (153 vs 221 GB/s ceiling): 4-byte accesses per thread underutilize the LSU; 16B
  accesses fix it. This is the clearest vectorization win in the elementwise family.
- **Checklist**: vectorized I/O ✓ (uint4); coalescing ✓; alignment gate ✓ (uintptr check);
  smem/shuffles/tensor cores n/a (pure streaming).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (npix % 4 == 0 && aligned)` → uint4, else the
ENTIRE image scalar) is replaced by bulk+tail: the uint4 path (= 4 pixels /
16 bytes per thread) ALWAYS runs over the first npix/4*4 pixels when the
buffer is 16B-aligned; a 1-launch 4-thread pixel-tail kernel handles the
remaining <4 pixels. The alignment check stays (misaligned uint4 would
fault), but ragged npix no longer downgrades the whole image to scalar.

Bench (perf shape 4096x5120 = 20.97M px and the ragged 1023x1023 =
1,046,529 px, npix % 4 != 0): new bulk+tail 0.722 ms (232 GB/s) at the perf
shape; 0.0125 ms at the ragged shape (in-place read+write). Harness PASS on
all spec shapes including {1x1, 1x2, 2x2, 1x3, 3x5, 257x131}. bench.cu
added (both shapes; spot-check skips alpha bytes — they are never inverted).

## Efficiency extra pass round 2 (2026-12-04)

bench.cu already shipped. Baseline re-measure: **0.6430 ms / 261 GB/s @
4096x5120** (96% of the ~273 GB/s ceiling — in-place read-modify-write).

Variant sweep (bench_variants.cu, double-invert-identity gate — bad=0
bytes for every variant):

| variant | ms (GB/s) | verdict |
|---|---|---|
| v0 shipped (256 thr, 1x uint4) | 0.6479 (258.9) | baseline |
| v1 2x uint4 ILP | 0.6545 (256.3) | loses -1% |
| v2 threads=512 | 0.6436 (260.7) | flat (noise) |
| v3 persistent 98 blocks | 0.6825 (245.8) | loses -5% |
| v3b persistent 196 blocks | 0.6872 (244.1) | loses -5% |

**Verdict: documented no-go.** The in-place RMW pattern at 261 GB/s (96%
of ceiling) is at the wall; extra ILP does not add read streams the DRAM
isn't already serving, and persistent grids lose 5%. The 1023x1023 bench
row (725 GB/s) is L2-resident (4 MB) and confirms the ceiling is DRAM,
not execution. Shipped kernel unchanged.

## Round-26 (2026-12-12, launch-bound: the tail launch removed)

The T59 bulk+tail form launches a separate 1x4 `invert_tail_kernel` whenever
`npix % 4 != 0`. At 1023x1023 (`npix = 1046529`, `rem = 1`) that second launch
is a large fraction of a 0.0116 ms kernel. Folding the <=3 leftover pixels
into block 0's first 4 threads removes it outright:

| shape | shipped (bulk+tail) | fused (1 launch) | delta |
|---|---|---|---|
| 4096x5120 (even, tail never fires) | 0.6318 ms | 0.6280-0.6412 ms | neutral |
| 1023x1023 (odd, tail fires) | **0.0116 ms** | **0.0099 ms** | **-14.7%** |

Baseline re-measured 3x under the bench lock (0.0116 / 0.0116 / 0.0116 —
remarkably stable); fused 3x (0.0100 / 0.0100 / 0.0097). A same-process A/B
with min-of-50 on both forms gave -13.3% / -13.5% / -14.4% / -15.2% across
four runs.

**Correctness: 0 mismatches on all 20,971,520 and 1,046,529 pixels** against a
pristine copy (RGB inverted, alpha untouched). The grid guard is
load-bearing: `(n4 + 255) / 256` is **0** when `npix < 4`, so without
`if (blocks == 0) blocks = 1;` the tail never runs.

**Why not a CUDA graph** (the technique round 24 was scoped around): a
captured single-kernel replay measures 0.00177 ms against 0.00166 ms for the
raw launch it replaces — replay is 6.6% SLOWER. A graph collapses MANY
launches into one submission; with one launch there is nothing to collapse.

**Scope note.** This is the third problem where the T59 tail launch was the
real overhead (after silu and value-clipping in round 24 p05/p06). It is
size-dependent: at 4096x5120 the kernel is 0.63 ms and the launch is 0.3%, so
the fused form is neutral there. The fix pays only where the kernel is
smaller than the launch cost.

Harness PASS (cuda leg). Phase-2 legs fail on the unmodified baseline
identically (`/tmp/p2env` absent after the Dec 10 outage) — pre-existing.
