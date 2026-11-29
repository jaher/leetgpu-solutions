# fused-rope-causal-attention — transcript

## Goal

LeetGPU #153 (hard). Llama-style causal GQA attention with rotate-half
RoPE fused in: element d pairs with d+m (m = d/2); query row i rotated
with table row i, key row j with row j; cos/sin are arbitrary tables
in [−1, 1] (the platform generates standard base-10000/500000 tables
but the kernel must not assume a geometric structure); V unrotated;
inputs must not be modified. Perf shape Hq=16, Hkv=4 (group 4), S=4096,
d=64 — 17.2 GFLOP.

## Design

The #152 softcapped-SWA structure with the window = the full causal
prefix, plus RoPE folded into staging:

- **Rotation factorizes over the tile walk**: each warp rotates its q
  with row i ONCE into a per-warp smem row; the cooperative staging
  loop rotates each K row with its own position's table row as it
  stages (2 loads + 4 FMA per element pair, inline). The score dot is
  then a plain rotated-vector dot — no per-(i, j) rotation work in the
  hot loop, and K rows are rotated once per tile instead of once per
  query.
- **`fr_kernel<D>` (solo)** — block per (8 rows, head): union tile walk
  [0, row_hi], two-pass online softmax with per-warp score slots,
  lane-partitioned V accumulate.
- **`fr_kernelG<D, G>` (GQA-shared, G ∈ {2, 4})** — block covers G
  query heads × 4 rows (G·4 warps ≤ 512 threads): the rotated-K tile
  serves all G heads — G× less K/V traffic (the solo kernel re-read
  the shared K 4× at the perf shape).
- smem budgeted by runtime tile = min(128, 22528/(2·d)) — the D=128
  case needs tile 88 to fit 96 KB.

## Development with failures

1. **Static FR_TILE=128 blew the smem budget at D=128**: 2·128·128 +
   scores + rotated-q rows = 139 KB — over even the 96 KB opt-in; the
   launch failed silently (123 sentinels — the platform's prefill) on
   the base500k case. Fix: runtime tile sizing (#132's CHUNK pattern).
2. **Template-D staging OOB (the #132 lesson, second occurrence)** —
   odd head dims (d=34) hit the default `<128>` bucket whose staging
   loop indexed with the template D; fixed with a runtime `Dr` guard
   on every tensor touch before the first run.
3. The GQA-shared kernel passed the spec on the first run and halved
   the wall time (108.2 → 55.7 ms).

## Verification

- `harness/specs/fused-rope-causal-attention.cu`: statement example
  (hand-checked 12 output values — 90° per position on pair 0),
  single token (output = V row whatever the rotation), S=7, GQA 2/2,
  **arbitrary angles** (random non-geometric tables — catches any
  cos(i−j) factoring shortcut), GQA 8/2 mapping trap, MHA non-pow2
  d=34 (odd bucket), multi-query S=1000 d=128 base 500000 (Llama 3),
  realistic S=2048, perf shape — full (head, row) sweeps for small
  cases, sampled heads for big ones, against a CPU double reference
  applying the rotate-half convention to both sides. The spec also
  verifies the INPUTS are unmodified (download-and-compare). All 10
  cases PASS at 1e-5 + 1e-5 rel (platform tolerance).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at Hq=16, Hkv=4, S=4096, d=64, best of 5:

| variant | time | throughput |
|---|---|---|
| solo (per-head K staging) | 108.23 ms | 0.16 TFLOPS |
| GQA-shared ×4 (shipped) | **55.65 ms** | 0.31 TFLOPS |

The shipped K/V traffic ≈ 4.3 GB (group-shared staging) → ~18.5 ms
DRAM floor; the rest is the two-pass exp work over 16·4096·~2048
average-window scores at the family's warp-per-row rate. Full-causal
work is 4× #152's windowed shape — the 3.3× gap to its 17 ms is the
window.

## Teaching pass

- **Fold the rotation into staging, not the score loop.** RoPE's
  per-position rotation looks like per-(i, j) work; rotating K rows
  once as they're staged (with each row's own table entry) and q once
  per warp makes the score dot a plain dot. The tables are arbitrary
  (the spec's random-angle case catches any cos(i−j) factorization),
  so this staging-side rotation is the only valid fusion.
- **The rotate-half pairing is d ↔ d+m** — a staging thread computing
  element c reads its partner c±m; both halves come from the same
  row, so the tile layout is unchanged. Interleaved (GPT-J) pairing
  would change the index math only — the platform's targeted case
  would catch it.
- **Inputs must not be modified** — the kernel rotates into smem,
  never in place; the spec downloads Q/K after the run and compares.
  A "fuse RoPE by rotating the input tensors" shortcut fails this
  contract (and would corrupt other heads sharing the KV row).
- **The GQA-sharing and union-window block designs compose**: the same
  block-per-(rows × heads) shape from #152 carries over with the
  window boundary removed — the tile walk just runs to row_hi instead
  of a window-clipped start.
