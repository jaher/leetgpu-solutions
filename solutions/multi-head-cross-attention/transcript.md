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
