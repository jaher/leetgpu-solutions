# Connected Components — Mojo transcript (LeetGPU #79)

**Spec**: label[v] = min vertex ID in v's component; exact.

## Kernels

NO atomics on this driver path (re-confirmed — the SV hooking scheme
needs atomicMin, unavailable), so this is label propagation over a
host-built CSR adjacency:

- `gather_kernel` — one thread per vertex: `new[v] = min(labels[v],
  labels of CSR neighbors)` reading the OLD label array (no intra-round
  ordering effects).
- `changed_kernel` — per-lane changed slots; host folds.
- Host loop until no change (random-50k: 9 rounds; the path-1000
  self-check: 1000 rounds of trivial per-vertex work), then a full
  host path-compression and DSU-reference comparison.

## Mojo notes hit this round

- Int32/Int boundary casts everywhere: HostBuffer/Pointer indexing
  needs `Int` — every `hs[e]`, `fill[ui]`, `p[u]` read used as an
  index or compared against an Int needs `Int(...)` (a dozen sites).
- `nnz = deg[n]` is Int32 — cast once for buffer allocation.

## Result

```
case N=5 M=3 mode=2 rounds=2 ok (bad 0)
case N=1000 M=999 mode=1 rounds=1000 ok (bad 0)
case N=500 M=499 mode=2 rounds=2 ok (bad 0)
case N=50000 M=200000 mode=0 rounds=9 ok (bad 0)
== connected-components: mojo PASS
PASS connected-components (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh connected-components`.
