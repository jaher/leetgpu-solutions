# Transcript — Matrix Transpose (LeetGPU #3, easy)

*Reconstructed from the session's harness output and git history (commit
70e325b).*

## Goal

LeetGPU challenge 3: `output[c][r] = input[r][c]`. Input is rows×cols
row-major, output is cols×rows row-major, both float32 device buffers.
Signature:

```c
extern "C" void solve(const float* input, float* output, int rows, int cols);
```

Perf test 7000×6000. Tolerance atol=rtol=1e-5 (pure permutation → exact).

## Design

Classic shared-memory tiled transpose with a **+1-padded tile** to kill bank
conflicts:

- 16×16 block loads a 16×16 tile of `input` into `tile[ty][tx]` (coalesced
  along x).
- After `__syncthreads()`, the block writes the tile out transposed:
  `output[y*rows + x]` where the block's (x,y) roles swap — global writes are
  coalesced along the *output's* contiguous dimension.
- `tile[16][16+1]`: without the pad, `tile[ty][tx]` writes in the second
  phase hit the same bank for 16 consecutive threads (32-bank stride-16
  conflict), halving store throughput.

Guards on both phases (`x < cols && y < rows` on load, `x < rows && y < cols`
on store) because the 16×16 grid rounds up.

## Development

```
$ ./harness/test.sh matrix-transpose
== matrix-transpose
PASS
```

First try. Harness shapes: 1×1, 2×3, 3×1, 2×2, 1×4, 4×1, 4×6, 8×8, 16×12,
32×8, 8×32, 17×33, 65×129, 511×257, and the 7000×6000 perf shape — the
non-multiple-of-16 cases (17×33, 511×257) are what exercise both guards.

## Verification

```
$ ./harness/test.sh matrix-transpose
== matrix-transpose
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- The transpose's twin hazards: uncoalesced access on one side or the other,
  and shared-memory bank conflicts. The padded tile fixes the second; the
  two-phase load/store with role swap fixes the first (one of the two sides
  is always coalesced; with the pad both are).
- The output index is `y*rows + x` — `rows` is the *output's* leading
  dimension (output is cols×rows). Off-by-one here passes square tests and
  fails every rectangular one; the harness includes both orientations.
- A naive kernel (no shared memory, direct `output[c*rows + r] = input[r*cols
  + c]`) is correct but reads with stride `cols` — the shared tile converts
  that strided global read into a coalesced global read + shared roundtrip.

## Vectorization round (audit 2026-11-29)

- **Current design**: 16x16 smem tile with +1 padding — both the global load and the
  transposed store are fully coalesced through the smem round-trip; the +1 padding kills
  the transposed-side bank conflict. This IS the book's transpose recipe.
- **Variants measured** (8192^2, 50 iters): 16x16 padded **2.571 ms** (209 GB/s) vs
  32x32-tile **2.664 ms** (201 GB/s). 16x16 wins.
- **float4 path**: evaluated on paper — a 32x32 tile with float4 loads needs the output
  column writes split per-component across threads (output columns are input rows, which
  the f4 grouping does not respect), requiring either 4x more smem traffic or a diagonal
  block remap; the measured DRAM-peak numbers (209 GB/s on a 2-stream kernel) leave no
  headroom for it to pay. Recorded as OPT with this reason per the vectorized-I/O bar.
- **Checklist**: coalescing ✓ (both sides via smem); bank conflicts ✓ (+1 padding);
  vectorized I/O — evaluated, rejected (no headroom, component-split cost); smem tiling ✓.
