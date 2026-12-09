# rmsnorm-w8a8-linear — transcript

## Goal

LeetGPU #149 (hard). Fused RMSNorm + W8A8 linear, the SmoothQuant-style int8
inference path: per token row, RMS-normalize, scale by `gamma`, quantize to int8
with a symmetric per-token scale `s_i = max|y|/127` (round-to-nearest-even),
then int8×int8 GEMM with **exact int32 accumulation**, and dequantize as
`out = acc · s_i · w_scale_j` (per-channel weight scale). Perf shape
M = N = K = 4096 (137 GFLOP of int8 work).

Constraints that shape the solution:
- quantization is RNE (`rint`), not truncation;
- the product of two int8 values is exact, so the GEMM must accumulate in
  int32 — any fp path loses bits and shows up as systematic error on large
  cancelling sums;
- an all-zero row makes `s_i = 0` → division by zero unless guarded (q = 0).

## Design

Two kernels.

**1. `w8a8_quantize_kernel` — one block per row (256 threads).** The row is
staged in dynamic smem (K·4 bytes, opt-in up to 96 KB on GB10 — covers K up to
24576; the perf shape's K = 4096 uses 16 KB). Three smem-resident passes:

- mean-square Σy² in double partials → `rstd = 1/sqrt(mean + eps)` (the
  1e-6 epsilon matches the statement);
- normalize in place (`y = x·rstd·gamma`) while reducing `max|y|` with a
  shuffle butterfly;
- `s_i = max/127`, then `q = clamp(rint(y/s_i), -127, 127)` written as int8,
  and `row_scale[row] = s_i`. The `s == 0` case (all-zero row) writes q = 0
  and scale 0 instead of dividing by zero.

**2. `w8a8_gemm_kernel` — the house regblock (64×64 tile, 16×16 threads,
4×4 register micro-tile) retargeted to int8.** The key difference from the
fp32 regblock is data layout: `__dp4a` multiplies four **consecutive k**
elements at once, so the smem tiles must be **k-major** — `As[m][k]` with
`WK + 4` padding (the +4 keeps each row's int reads 4-byte aligned despite
WK = 16 being padded by 4). Per k-chunk of 16, each thread issues 4 `int`
loads per A/B operand and 16 dp4a FMAs — 4 int8 MACs per instruction,
int32 accumulators, exact by construction. Epilogue reads the row scale once
per thread-row and dequantizes: `out = (float)acc · s_i · w_scale[gn]`.

Buffer policy: the int8 activation tensor (M·K bytes) and row scales are
per-call `cudaMalloc`'d scratch — at the perf shape that is 16 MB + 16 KB,
allocated once per `solve` call. (The grow-on-demand static cache used
elsewhere wasn't needed: allocation happens once per call here and the GEMM
dominates.)

## Development with failures

1. **dp4a packing bug (the main one).** The first draft kept the fp32
   regblock's column-major tiles and loaded operands as
   `*(int*)&As[kk][m]` — reading 4 **different m rows** at the same k, i.e.
   `dp4a(A[k..k+3][m], B[k..k+3][n])`, which multiplies mismatched k
   elements. Symptom: perf-shape case failed with large random-looking
   errors while small cases (K ≤ 16, single k-chunk) passed — because with
   one k-chunk the four `av` lanes never mix rows. Fix: store tiles k-major
   (`As[m][k]`, `idx % WB` = m) so `&As[m][kk]` is 4 consecutive k's, and
   read `*(const int*)&As[ty*WR+i][kk]`. This is the same lesson as the
   fp8 LUT problem: **dp4a demands k-major tiles; transpose the smem layout,
   not the math.**
2. **RNE boundary flips vs. the reference.** `rintf` in the kernel and
   `rint` in a double-precision reference can disagree on values exactly at
   a .5 boundary (the float vs double quotient of `y/s` straddles
   differently). One flipped level shifts that output by
   `s_i·w_scale_j·W` — tiny but nonzero. The spec explicitly allows this,
   so the harness tolerance is 3e-3 absolute + 1e-4 relative rather than
   pure relative, and the reference itself quantizes with per-level `rintf`
   so the distributions match.
3. **s == 0 guard.** An all-zero x row gives max|y| = 0 → s_i = 0 → `y/s`
   = NaN without a guard. The kernel checks `s == 0.0f` and writes q = 0
   for the whole row (dequant then yields exactly 0 for every output in
   that row). Covered by a dedicated harness case.
4. **Early full-mask shuffle in a guarded loop** — avoided here by keeping
   the mean-square/max reductions unguarded (every thread iterates the same
   `j < K` stride loop shape, so all 256 lanes reach both butterflies);
   this is the GB10 hang class from the mamba2 readout, not repeated.

## Verification

- `harness/specs/rmsnorm-w8a8-linear.cu`: statement example (hand-checked
  values [0.9045, −0.2991, 0.1809; 0.5, 0, 0.4]), all-zero row, 60× outlier
  row (the SmoothQuant motivation), odd dims (K=61), moderate (64×128×256),
  perf shape (4096³) — all PASS; reference in double with per-level rint.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all compile OK.
- Full suite `tests/run_all.sh` green before commit.

## Benchmarks (GB10, sm_121)

From `bench.cu` at M = N = K = 4096 (best of 5):

| variant | time | throughput |
|---|---|---|
| quantize + int8 dp4a GEMM | **23.32 ms** | 5.89 TFLOPS (int8/dp4a) |

Breakdown at the perf shape: pass 1 streams ~32 MB of x and writes 16 MB of
int8 (≈2 ms at DRAM rate); pass 2 does the 137 GFLOP int8 GEMM at ~6.4
TFLOPS effective (~21 ms). dp4a on GB10 (consumer-class SMs) delivers
roughly half the fp32 regblock's CUDA-core throughput per clock per lane
count — the 4× per-instruction packing is offset by int8 being 4 bytes
lighter on smem bandwidth, netting ~5.9 TFLOPS, about 2× the fp32 regblock
figure at equal tile size. No tensor-core path was attempted: the House
regblock + dp4a already lands in family range and imma tensor cores would
need mma.aligned fragment plumbing for ~2× more.

## Teaching pass

- **dp4a is a layout contract, not just an instruction.** `__dp4a(int a,
  int b, int c)` computes Σ aᵢbᵢ over the four *bytes* of each int — so
  whatever smem tile you build, the four int8 values in one int word must
  be four consecutive k's *for both operands at the same (m,n)*. The natural
  m-major tile (matching global row-major layout) puts 4 consecutive m's in
  a word instead; the fix is a k-major tile with +4 padding. When a packed
  instruction replaces a scalar one, re-derive the smem indexing from the
  packing order, don't reuse the fp32 tile.
- **int8 GEMM wants int32 accumulators, and dp4a gives them for free.**
  Products of int8 values are ≤ 16129 and a K=4096 dot product is ≤ 6.6e7 —
  comfortably inside int32. Exactness matters because the dequant scale is
  tiny (w_scale ≈ 1/(127·√K)); the *relative* error of an fp32 accumulator
  would be fine, but exactness costs nothing with dp4a and removes an
  entire class of tolerance arguments.
- **Per-row max quantization (s_i = max|y|/127) is fragile by design** —
  one outlier element crushes every other element's resolution (the 60×
  outlier case). That is precisely why SmoothQuant exists: smooth the
  activation magnitudes *before* this kernel by folding a per-channel
  divisor into the previous layer's weights. Our job here is only to
  implement the primitive faithfully, guards included.
- **Zero-row / zero-scale guards are part of the spec, not paranoia.** Any
  `1/s` quantization scheme divides by a data-dependent scalar; the degenerate
  data case (all-zero row) is one harness case away from a NaN sweep of the
  whole output row.

## Efficiency sweep round 9 (2026-12-05)

Baseline re-measure: **23.169 ms** (bench.cu at M=N=K=4096; 5.93 TFLOPS
int8/dp4a). Pathology: per-call `cudaMalloc`/`cudaFree` of the 16 MB
quantized-activation buffer + row scales. Fixed with the cached-workspace
pattern. Re-bench: **22.301 ms (-3.7%, 6.16 TFLOPS)**. CUDA harness bar
PASS.

## Round 18 — int8 IMMA tensor path (2026-12-09)

Baseline re-measure under flock: **22.136 ms** best-of-5 (6.21 TFLOPS
dp4a), matching the recorded 22.301 within run-to-run noise.

**Tolerance gate: passed by construction.** The IMMA instruction
`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` accumulates in EXACT
s32 — bit-identical numerics to the shipped dp4a path (products of int8
values are exact; a K=4096 dot is ≤ 6.6e7, inside int32). No 3x-split
or fallback needed; the only question was speed.

**Fragment layouts were delta-probed on GB10 before any kernel was
written** (the fp8-block-scaled-gemm round probed e4m3 the same way;
uniform data hides row/col swaps). Findings, all verified by single-1
sweeps AND a full random-matrix exactness check:

- signature: A = 4 regs, B = **2 regs** (the 1-reg form fails ptxas
  "argument vector size mismatch"; PTX ISA documents B as 2 x b32),
  D/C = 4 regs;
- A: lane (g,t), g=l>>2 t=l&3, holds rows g/g+8 at k-quads
  4t..4t+3 and 16+4t..+3;
- B: same k-quads for column g — and crucially the B operand is the W
  matrix **as stored** (row-major [N][K] = k-contiguous per n-row): no
  transpose anywhere, unlike every fp16/tf32 tile in this repo;
- D: d0/d1 = row g cols 2t/2t+1, d2/d3 = row g+8 (same as the tf32
  m16n8k8 D layout).

Two crash classes in the bring-up, both probe-caught before the harness:

1. **ks-offset bug (the classic):** the second k-step of a TK=64 chunk
   re-used the first step's fragment indices — av[2]/av[3] read k
   16..19 of every chunk instead of ks+16..+3. Small-shape probes
   (K=64 single chunk) passed; K=256 failed on ALL cells. Fix: index
   every fragment load with the running ks offset.
2. **Fragment-count bug:** 8 n-fragments per warp cover only 64 of the
   warp's 128 columns — cols 64..127 silently never computed. The
   single-1 probe column map (values 1..8 per lane pair) is what
   revealed the true D mapping; the fix is 16 fragments (acc[16][4],
   64 accumulator registers — same footprint as the house tf32 kernels).

**Staging adjudication (all measured at M=N=K=4096, best of 5):**

| variant | GEMM time |
|---|---|
| scalar 4B staging, strip order | 2.300 ms (59.8 TF) |
| scalar 4B staging + Hilbert | **2.192 ms (62.7 TF)** |
| cp.async 2-stage pipeline (99 KB optin) + Hilbert | 2.546 ms |
| cp.async 2-stage (64 KB request) + Hilbert | 2.523 ms |
| TK=128 single-stage + Hilbert | 3.262 ms |

The cp.async pipeline LOSES to synchronous 4B staging here. Two measured
reasons: (a) an sm_121 cp.async carveout quirk — staging into a high
offset of an exactly-sized dynamic window faults (B at +8192 of a 16 KB
request = illegal memory access; the same address with a 32 KB request
works; the house 99 KB-optin kernels never hit it because their request
always dwarfs the footprint) — so the pipeline needs a big request,
which caps residency at 1 block/SM; (b) the 16 KB synchronous footprint
runs 2 blocks/SM, and cross-block overlap beats intra-block prefetch.
TK=128 (32 KB footprint, 1 block/SM) confirms the occupancy mechanism:
3.26 ms. A 16B-vector staging variant segfaulted (static-smem + int4
edge-path miscompile) and was not pursued — the 4B form already runs
the GEMM at 62.7 TF, ~4x the whole-problem baseline.

The IMMA issue-rate ceiling was measured directly (register-fed mma
loop, no staging): **247.6 int8 TFLOPS** — the shipped kernel's 62.7 TF
GEMM stage is staging/L2-bound, not mma-bound.

**Result: bench.cu M=N=K=4096 best-of-5: 22.136 -> 4.906 ms (-77.8%,
28.0 TFLOPS whole-problem).** CUDA harness bar PASS (6/6 cases,
including odd-dims K=61 via the per-byte edge path — the 4B fast path
requires K%4==0, everything else stages per-byte zero-padded);
multiarch sm_90a/sm_100a/sm_121 all compile the IMMA path (m16n8k32
s8 is available on all three); triton/pytorch legs PASS (mojo leg:
pre-existing platform gap — no /tmp/p2env/bin/mojo in this container).
