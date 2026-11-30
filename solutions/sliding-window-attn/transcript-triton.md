# Transcript — sliding-window-attn (Triton, GB10 / sm_121)

**Problem (#59, hard):** single-head SDPA restricted to keys
[i−w, i+w] clamped to [0, M); w ≤ 32, d ≤ 128; softmax over the
window. fp32, tol 2e-3 + 2e-3 rel. Perf shape M=5000 d=128 w=32
(values [-1,1]).

## Design

One program per query row — the window is at most 65 keys, so a
single BN=128 tile covers it; flash online softmax over that tile
with the KEEP-form window mask (`rn >= lo & rn <= hi`, the #104
lesson — the drop form leaves out-of-window lanes holding exp
garbage). Both edges clamp: `lo = max(m−w, 0)`, `hi = min(m+w,
M−1)`; the tile loop runs `range(lo, hi+1, BN2)` so rows near the
edges stream fewer keys. BD padded to next_pow2(d) with zero-masked
loads (odd d=7 case). Score dot as an elementwise-multiply rowsum
(`tl.sum(qv[None,:] * kt, axis=1)`) — a (65, BD) × (BD,) shape
where tl.dot's minimum dimensions wouldn't fit anyway.

## Spec harness (`harness/specs2/sliding-window-attn.py`)

fp64 reference (per-row clamped window slice, softmax, weighted
sum), 777-prefilled outputs, 9 cases mirroring the CUDA spec: both
statement examples (hand-checked 2.5101628 / 3.5618298 rows
verified), M=1, w > M (clamp both sides), w=32 edges, odd d=7,
d=128, moderate [-1,1], reduced perf. The CUDA spec's note stands:
±100 inputs at d=64 diverge from ANY double reference at
cancellation cells, so the moderate/perf cases use [-1,1].

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh sliding-window-attn --skip-cuda
PASS sliding-window-attn (triton:PASS pytorch:PASS mojo:PASS )
```
