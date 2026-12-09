# multi-head-cross-attention — transcript

## Goal

LeetGPU #26 (hard). Encoder-decoder cross-attention: Q (M,H,D) attends to
ALL encoder K/V (N,H,D) — non-causal, M ≠ N allowed. Layout
(position, head, dim): element [p,h,d] at `((p·H + h)·D + d)`. H ≤ 64,
D ≤ 256. Perf shape M=1024, N=2048, H=16, D=128 — 17.2 GFLOP.

## Design

The #12/#74 flash-attention kernel (warp-per-row, lane-per-key online
softmax, float4 KV staging, (m, L, acc) butterfly), one launch per head.
Adaptations: head_stride = H·D passed separately from D (the #74 packed-
buffer lesson applied up front); the KV staging loop made BLOCK-UNIFORM (see
failures); the accumulator templated on a compile-time D-bucket
(`template<int D4V>`, switch-dispatched per D) so register usage scales with
the actual head width; the smem opt-in raised above 48 KB for D=256 (64 KB
tiles); a scalar fallback covers D % 4 ≠ 0.

## Development with failures

Four bugs — a Hard-problem debut that earned its difficulty rating:

1. **The spec's example arrays were (head, position, dim) while the layout
   is (position, head, dim).** I transcribed the statement's per-head
   matrices contiguously (head-major) instead of interleaving per position.
   The kernel was right; the test data scrambled heads. Fixed by
   regenerating the example arrays position-major and re-deriving the want
   values in flat order. **When hand-transcribing example tensors, write
   the flat index formula FIRST and fill from it, never from the visual
   matrix order.**
2. **Block-uniform staging violated (the #46 lesson, attention form).**
   The key loop was gated by `row_ok` — for M % 4 ≠ 0, dead warps skipped
   the KV staging entirely, leaving ¾ of each smem tile garbage; every row
   in a partial block read wrong keys. Signature: M=4 passes (full block),
   M=1/2/3 fail on ALL cells. Fix: staging iterates for all warps; only the
   per-row score/accumulate is row-gated. The gpt2/llama blocks never hit
   this because their T values made full blocks (and T=1 staged a single
   key row that warp 0 covered alone) — the bug was dormant in the family
   until M=1 met N>32.
3. **acc[64] sized for float4-units but indexed by dims.** Widening head
   support to D=256 overflowed the 64-float accumulator at index 128+ —
   silent corruption → illegal memory access at D=256 (caught first as a
   crash, then as unwritten outputs after the acc fix). Fixed with
   `acc[D4V·4]` sized by the template parameter.
4. **Output write covered only the first 128 dims.** `base = lane·4 < D`
   writes one float4 per lane = dims [0, 128) — for D=256 the upper half of
   every row stayed at its initial value (777 sentinel: 32768 unwritten
   cells = exactly half). Fixed: each lane writes float4s `lane, lane+32,
   lane+64…` in a stride loop.

Performance note: the initial 256-float acc (pre-templating) ran at 0.32
TFLOPS — register spilling from the oversized accumulator. The D4V
template (acc sized to the actual D) recovered to 47 ms; still far below
the #74 kernel's 3.2 TFLOPS at D=64 — the D=128 KV tile (32 KB smem) and
128-deep accumulators halve occupancy vs the D=64 sweet spot. The fused
multi-head grid-z launch is the documented next step.

## Verification

- `harness/specs/multi-head-cross-attention.cu`: statement example (both
  heads, hand-checked), M=1/N=1 (softmax over one key = V), M=1/N=4096
  (single query row, max keys — the partial-block trigger), odd-D (scalar
  fallback), H=64/D=256 maxima (smem opt-in + full accumulator), moderate,
  perf shape (8 sampled rows × all heads) — all PASS against a CPU double
  reference at 2e-3 + 2e-3·|ref|.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=1024, N=2048, H=16, D=128, best of 5:

| variant | time | throughput |
|---|---|---|
| 16 sequential flash launches (templated acc) | **46.99 ms** | 0.37 TFLOPS |

The register-pressure analysis: acc[D] floats per thread (128 at the perf
shape) + the online-softmax rescale per KV tile puts this kernel at 1 block
per SM — a third of the #74 config's occupancy. Paths forward (documented,
not taken): fuse all H heads into one launch with grid.z = H (amortizes
launch overhead, no register relief); split D across two warps (halves acc
per thread); tensor-core path. 47 ms is inside family range (NMS 54 ms,
radix 42 ms, LCE 107 ms) so correctness-first ships.

## Teaching pass

- **A partial block is a different kernel execution than a full one.** Any
  loop that warps run COOPERATIVELY (staging) must iterate on a
  block-uniform condition; per-row gates belong only on row-local work.
  The failure signature — "full blocks pass, partial blocks fail on every
  cell" — is diagnostic; the gpt2/llama reuse never triggered it, which
  shows how a latent bug survives until a shape crosses the boundary.
- **Array sizing must follow the INDEX space, not the intuition.** acc was
  "64 floats" because the first kernel used D=64; D=256 indexes it 0..255.
  Every array in a generalized kernel needs its size derived from the
  parameter's maximum, and the illegal-access that results otherwise can
  surface as ANY downstream corruption (here: unwritten outputs after the
  crash was fixed).
- **Sentinel-value diagnostics are cheap and precise**: prefilling output
  with 777 and counting unwritten cells turned "half the output missing"
  into "first=128, count=32768 = exactly dims [128,256) of every row" —
  the stride-loop bug read straight off the pattern.
- **Register pressure is a first-order performance constraint for flash
  kernels.** acc[D] lives entirely in registers; D=128 halves occupancy vs
  D=64 (measured: 3.2 → 0.37 TFLOPS with the untemplated acc[256]). Size
  accumulators by template bucket, not by worst case.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale in source: head bases are pos*head_stride + head*D, so
D % 4 != 0 misaligns every head's float4 Q/K/V loads and O stores. The
scalar kernel covers D % 4 != 0; the perf shape D=128 always takes the
float4 path. Harness PASS.

## Efficiency sweep round 14 (2026-12-05)

Baseline re-measure: **44.931 ms** (bench.cu at M=1024, N=2048, H=16,
D=128). The transcript's documented next step — the fused multi-head
grid-z launch — implemented: the H serialized per-head launches replaced
with one grid.y = H launch (head_off derived from blockIdx.y inside the
kernel when gridDim.y > 1). Re-bench: **40.671 ms (-9.5%, 0.42 TFLOPS)**.
CUDA harness bar PASS.

## Round 18 — tensorization (2026-12-09)

**Tolerance gate first.** The harness bar is 2e-3 + 2e-3*|ref| vs a
double reference — looser than GQA's 1e-3, but the raw-score probe says
plain tf32 cannot pass at D=128: on N(0,1) inputs the plain-tf32 QK dot
measures 2.3e-1 worst error (host probe, /tmp/mhca18/probe_tol.cpp) and
an end-to-end simulation with that perturbation lands at 5.6x the bar —
the softmax does NOT divide it out. 3xTF32 split-precision (the
matrix-multiplication T52 scheme: hi = tf32(x), lo = x - hi; C =
Ah*Bh + Ah*Bl + Al*Bh) measures 3.5e-5 raw, and end-to-end the full
fused kernel lands at 0.000x the bar (0 bad cells in every probe).
**3xTF32 it is.**

**Design (three probes, /tmp/mhca18/probe_*.cu).** The starting point
was the shipped grouped-query-attention round-18 kernel — same D=128,
KTILE=32, non-causal structure — re-pointed at the (position, head,
dim) layout with grid.y = H. Its 16-row-block form measured 14.8 ms
but audits to 4x redundant mma work: with role = warp>>2 only 4
distinct (row-tile, key-chunk) assignments exist for 16 warps, so four
warps compute identical chains (GQA used those dup warps for 4 heads;
MHCA has no in-block head multiplicity to absorb them).

- *KTILE=64* (deeper key tiles, all 16 warps distinct): same 14.7 ms
  AND wrong — the PV phase split each output cell's key sum across four
  warps' register accumulators with no combine step; last-writer-wins
  garbage, 15851/16384 cells bad. Isolated in
  /tmp/mhca18/dbg_kt64_pv.cu. **A PV accumulator must own ALL keys of
  its dim slice — key-split PV needs a cross-warp combine, which is
  exactly the structure that lost in shared-prefix (332.9/184.7 ms).**
- *QROWS=32* (two 16-row A tiles per block): warp decode tile =
  warp>>3, krole = (warp>>1)&3, drole = krole^(warp&1). QK and PV
  still accumulate per-warp over all 32 keys (no split), but the dup
  factor drops 4x -> 2x and the K/V DRAM traffic halves (each block's
  key sweep covers 32 query rows). **7.28 ms** — shipped.

Edge shapes all exact by construction (zero-staged q rows, -inf key
mask): probe grid M=1/8/16/33/127/512, N=1/33, H=1/4/64 — 0 bad cells
everywhere; perf-shape H=64 even lands at 28.6 ms (vs ~160 ms
CUDA-core). The tensor path dispatches for D == 128 only; every other D
falls back to the shipped CUDA-core kernels (renamed
mhca_cuda_core_solve), and sm_90/sm_100 keep those entirely.

**Fragment-map discipline.** The mma fragment layouts are the
maptest/dbg13/dbg16warp-validated ones from the rope/GQA rounds,
transplanted verbatim. The one new mapping (16 warps x the role split)
was itself coverage-tested on distinctive values
(/tmp/mhca18/dbg_16warp.cu: 512/512 cells correct, 0 unwritten)
before any full-kernel probe ran. The earlier dbg_row/dbg_row2 tests
that "failed" were mis-written references (staging B through the wrong
axis), not hardware surprises.

**Benchmarks (GB10, sm_121, best of 5):**

| variant | time | throughput |
|---|---|---|
| r14 shipped (grid.y=H fused launch) | 40.671 ms | 0.42 TFLOPS |
| fresh re-measure of the same | 39.3-39.5 ms | 0.44 TFLOPS |
| 3xTF32 tensor, 16-row blocks | 14.8 ms | 1.16 TFLOPS |
| KTILE=64 (broken PV split) | 14.7 ms | — |
| **3xTF32 tensor, 32-row blocks (SHIPPED)** | **7.33 ms** | **2.34 TFLOPS** |

**5.5x** over the shipped kernel. ptxas: 128 registers, 0 spills; smem
57,728 B/block (one block per SM at 512 threads).

**Verification.** CUDA harness 7/7 PASS (example, single-key,
one-query, odd-D, max-HD, moderate, perf-shape). multiarch sm_90a /
sm_100a / sm_121 OK. tests/run_exercise.sh: cuda PASS, triton PASS,
pytorch PASS (mojo leg platform-blocked — no /tmp/p2env/bin/mojo binary
in this container, the pre-existing gap noted in EFFICIENCY_PASS.md; no
mojo file touched).

**Teaching points.**

- **Duplicate warps are a design smell, not a free lunch.** When a
  block's warp count exceeds the distinct (tile, role) assignments,
  the surplus warps either do redundant work (4x here) or tempt you
  into splitting an accumulator that must stay whole. The fix is to
  change the block geometry so warp count and assignments match — here
  32 query rows per block absorbed the surplus at 2x, halved DRAM
  traffic, and kept every accumulator whole.
- **The tolerance bar's arithmetic must be probed end-to-end, not
  assumed from a neighbor's number.** GQA's 1.6e-2 plain-tf32 error
  did not transfer: at MHCA's N(0,1) inputs and 2e-3 bar the plain
  path is 5.6x over end-to-end while 3xTF32 is 3.5e-5 raw — both
  sides of the gate needed their own probe.
