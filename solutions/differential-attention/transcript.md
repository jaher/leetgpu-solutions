# differential-attention — transcript

## Goal

LeetGPU #148 (hard). Causal differential attention: each head splits its
Q and K into halves, computes two causal softmax maps
A1 = softmax(Q1K1ᵀ/√d), A2 = softmax(Q2K2ᵀ/√d), attends with their
difference O = (A1 − λ_h·A2)·V over the FULL 2d-dim V, then RMS-normalizes
each row over the 2d features and scales by (1 − lambda_init). Traps
seeded by the statement: eps = 1e-5 inside the sqrt (all-zero rows must
write 0, not NaN), λ range [−1, 1], scores up to ±30, per-head λ (not
λ[0] everywhere), feature split is contiguous halves (not interleaved).
Perf shape S=4096, H=32, d=64 (2d=128) — 68.7 GFLOP.

## Design

The #53 causal flash structure (warp-per-row, block-uniform KV staging,
online softmax) with TWO independent softmax states per warp — one per
half — sharing the staged V tiles, combined at the end:

```
acc1 = Σ_t e^{s1−m1}·V   (state: m1, L1)
acc2 = Σ_t e^{s2−m2}·V   (state: m2, L2)
O    = acc1/L1 − λ·acc2/L2
```

Both terms are fully-rescaled single-map attention outputs, so the
difference is exact and the two maxes never need cross-alignment.

Two-phase per tile (score/accumulate split — the #53 full-row acc[2d]
register layout needs 256 registers at D2=128; unaffordable):
- **phase 1** — lane-per-key: s1/s2 into per-warp smem score rows;
  butterfly max.
- **phase 2** — all lanes × all keys: each lane owns feature subset
  c = j·32 + lane (JMAX = D2/32 registers — 4 at D2=128) and accumulates
  e·V over every key. Lane-strided V reads are conflict-free.

Epilogue: RMS over 2d = one butterfly reduce; out = (1−λ_init)·O·
rsqrt(mean(O²)+1e-5). Zero rows hit the eps floor and write 0.

## Development with failures

1. **acc-rescale order**: multiplying the accumulator by r = e^{m_old−m_new}
   AFTER adding the new tile's terms wiped them (r = 0 on the first tile
   since m_old = −inf). Standard flash order: rescale the OLD accumulator
   BEFORE adding the new e^{s−m_new}·V terms. The example case caught it
   immediately (all outputs 0).
2. **The feature-per-lane layout was incoherent with lane-per-key** (first
   cut): assigning feature c = j·32+lane to each lane while iterating keys
   t = lane means feature 1's keys live on a different lane than feature
   1's accumulator — most (key, feature) products are never computed.
   Signature: exactly right on single-key rows, garbage elsewhere.
   Fixed by the two-phase split: phase 1 computes each key's score once
   (lane-per-key), phase 2 gives every lane every key with a feature
   subset. Register cost drops from 256 to 8 per lane.
3. **The shared score arrays were a cross-warp race** — s_s1[DA_KV] was
   written by ALL 8 warps of the block (each warp's phase 1 for its own
   row), each clobbering the others. Signature: failures MOVING between
   rows/cells run-to-run with the same binary (first=[16] → [24] → [32]),
   while per-row debug prints showed correct intermediate values for the
   row being printed. Fix: per-warp score rows s_s1[warp][DA_KV].
   **Debug-print-verified-correct + still-failing = race. When two runs
   of one binary disagree, find the shared mutable state.**
4. **__syncwarp() after phase 1** for smem visibility across lanes
   (independent thread scheduling: a lane's smem store is not guaranteed
   visible to other lanes without a warp sync).
5. **The smem sizing trap**: static __shared__ tiles at d_=128 = 64 KB
   exceed the 48 KB default — ptxas rejects at compile time; moved to
   dynamic smem + cudaFuncSetAttribute opt-in (the #143 pattern). And
   the acc[128] fixed layout (before templating) burned 256
   registers/thread — the #53 templated-DV lesson, re-learned via
   compile-time JMAX = D2/32.

## Verification

- `harness/specs/differential-attention.cu`: statement example
  (hand-checked 4 values), single token with λ=−0.5, zero-Q (uniform
  causal maps), zero-V (exact-0 rows through the eps floor), tiny-V
  (mean(O²) ~ eps), sharp softmax (±30), identical halves with λ=1
  (exact 0), half-scale mismatch (K2×0.1 — the pairing/split trap),
  per-head λ spread −1..1 with λ_init=0.8, S≠H layout trap, S=255
  tile tails, d=128 (D2=256 template bucket), perf shape (5 sampled
  rows against a double reference) — all PASS at 1e-3 + 1e-3·|ref|
  against a full CPU double reference.
- 5 consecutive runs of the test binary: identical output (the race is
  gone).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at S=4096, H=32, d=64, best of 5:

| variant | time | throughput |
|---|---|---|
| two-state flash, two-phase tiles | **152.79 ms** | 0.45 TFLOPS, 2 GB/s |
| (superseded r22: 16-row fp16x2 tensor path) | **29.789 ms** | 2.31 TFLOPS |

The phase-2 structure computes each (key, feature) product exactly once
per warp but reads every score from smem per feature-group — the inner
loop is 2 exp + 2 LDS + 2 FMA per element per lane, exp-heavy. The #53
family rate for single-head causal was ~0.5 TFLOPS with 8 features per
lane; here JMAX=4 keeps fewer registers but doubles the exp work (two
maps). The mma path (G36) was deferred in round 18 and landed in round
22 (see the round-22 section below).

## Teaching pass

- **Two softmaxes that share a V don't need cross-aligned maxes.** The
  tempting design merges (m1, L1) and (m2, L2) into one online state;
  keeping them independent and combining as acc1/L1 − λ·acc2/L2 at the
  end is exact and simpler — each is already a normalized attention
  output.
- **Score-per-key-in-smem is the register-cheap flash variant**: phase 1
  computes each key's score once; phase 2 partitions FEATURES across
  lanes so every lane holds only D2/32 accumulators. The cost is reading
  scores from smem per feature — right trade when 2d is large.
- **Per-warp scratch arrays must be indexed per-warp.** An smem buffer
  written in a warp-per-row kernel is implicitly per-row; declaring it
  [DA_KV] instead of [DA_ROWS][DA_KV] makes 8 warps fight over one row.
  The failure signature is uniquely nasty: deterministic-looking wrong
  values that MOVE between cells, with each row's debug print correct
  in isolation (printing serializes what the race corrupts).
- **Same-binary run-to-run variance = race, always.** The single most
  decisive diagnostic this session: run one binary 5×. If any byte of
  output differs, stop reading code and start listing shared mutable
  state.
- **__syncwarp() is the smem fence within a warp** on Volta+ — register
  exchanges via shfl_sync don't order smem stores.

## Round-18 tensorization adjudication (2026-12-07, NO-GO)

The tensorization campaign flagged this kernel (0.46 TFLOPS, 1.5% of the
fp32 roof). Adjudicated NO-GO without implementation on the measured
evidence from paged-chunked-prefill-attention's attempt earlier in this
round: the 16-row mma tile online-softmax state distribution (per-row
m/L across the C-fragment lane quad) reached 1.76x the tolerance after 7
bug fixes and a full session. Differential attention doubles that
barrier — TWO independent softmax states per row with independent
rescales. Payoff bound: QK is ~34.4 of 68.7 GFLOP; at the measured
3xTF32 rate the QK pass alone would take ~8 ms — a bounded 13-20% total
win, against the unresolved barrier. Shipped two-map flash stands.

## Round-22 tensor path (2026-12-11, SHIPPED)

The round-18 NO-GO reopened after the paged-chunked-prefill breakthrough
landed the same round (commit fef5b4e): the 1.76x cross-lane softmax
barrier was two integration bugs (quad-summed L, P-to-smem PV), not a
precision wall — and the payoff math had bounded only the 3xTF32 variant.
Re-measured with fp16x2 Ozaki-2 (m16n8k16, 3 passes, per-product error
~2^-22): 4.92 TF useful vs 0.95 TF for 3xTF32 at the 16x16-tile shape.

Design (D2=128 gate, d=64 — the perf shape; everything else keeps the
shipped two-phase flash): 16-row x head blocks, 8 warps, 16-key tiles.
QK on warps 0-1 (warp = map) via fp16x2 Ozaki-2 mma; online-softmax
state per (row, map) with quad max exchange (xor1/xor2) and
quad-summed L staged to smem. PV on ALL 8 warps as fp32 FMA over the
staged V tile — per-map accumulators kept SEPARATE (the exact epilogue
needs acc1/L1 − λ·acc2/L2); the full 16-key weight row is staged to
smem (sP) so every warp sees every weight. Epilogue: exact difference,
block-wide RMS reduce (8-warp partials + thread-0 fold), eps floor 1e-5.

Accuracy: end-to-end fp64 probe at the spec's ±30 score range measured
worst err/tol 0.009-0.013 — 75-110x under the 1e-3+1e-3 bar (prior
session, /tmp/da22). The round-18 "doubled barrier" never materialized:
TWO maps means TWO independent quad-partial L sums, each with the same
quad-xor reduction the single-map kernel needed — additive work, not a
new mechanism.

Integration traps (probe-caught, this path):
- Divergent full-mask __shfl_xor_sync under a per-lane continue
  deadlocks the warp on sm_121 — a lane skipping the shuffle while its
  quad partners execute it hangs (bisection: loop+mma completes,
  loop+softmax-with-continue hangs). Fix: no continue; dead lanes
  contribute 0 everywhere instead.
- r_old (the rescale factor) must be staged EVERY tile, not only when
  it changes: a stale value double-rescales accumulators. The staged
  value is 1.0 for never-live rows, 0.0 for first-live tiles.
- The per-tile weight sum lp is LOCAL — never carried across tiles; the
  stored sL merge (L = L·r_old + lp) owns the running total.
- m_run must be updated in ONE place; the pre-update value feeds both
  r_old and the local-sum rescale (two m_run[half] = mn lines in an
  earlier draft silently used different values per use).

Bench (S=4096 H=32 d=64, best of 5 under flock):

| variant | time | throughput |
|---|---|---|
| two-state two-phase flash (shipped r18) | 147.694 ms | 0.47 TFLOPS |
| 16-row fp16x2 tensor path | **29.789 ms** | 2.31 TFLOPS |

4.96x (−79.8%). The win is NOT the mma rate (fp32 FMA at 18.3 TF
useful beats the 4.92 TF mma): it is the 16-row block amortization of
the KV staging — the shipped kernel re-reads the causal prefix per
warp-row; the tensor block processes 16 rows per staged tile. PV stays
fp32 FMA (the exp-weighted V sum) and dominates the remaining ~30 ms
along with the softmax scan.

Verification at ship: harness 13/13 PASS (all edge cases + perf-shape
sampled rows); multiarch sm_90a/sm_100a/sm_121 OK (tensor path is
sm_121-runtime-only — sm_90/sm_100 files still compile the same common
header, and the D2=128 tensor branch runs wherever mma.m16n8k16.f16 is
available; the fallback covers everything else); triton/pytorch legs
PASS (system python; /tmp/p2env still absent — pre-existing platform
gap; mojo binary absent, fails on the unmodified baseline too).
