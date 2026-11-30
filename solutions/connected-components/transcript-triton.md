# Connected Components — Triton transcript (LeetGPU #79)

**Spec**: label[v] = min vertex ID in v's component; undirected edges,
self-loops/dupes OK; exact int labels; DSU reference. Perf N=1M,
M=5M.

## Structure

Shiloach-Vishkin style hooking + pointer jumping (the CUDA winner's
scheme):

1. `_hook_kernel` — one program per 1024-edge block; reads
   `pu = parent[u], pv = parent[v]`; the smaller root hooks the larger
   with `tl.atomic_min(parent[pv], pu)` (Int32 atomic_min — supported),
   both directions; a per-block changed flag via `tl.atomic_max` on a
   flag slot.
2. `_compress_kernel` — one program per 1024-vertex block;
   `parent[v] = parent[parent[v]]` (one level per round).
3. Host loop: hook → compress → fold changed flags; at fixpoint a final
   full pointer-jumping loop (host-side torch gather until fixpoint)
   collapses chains to roots.

All 6 spec cases pass (statement example, self-loop, dupes,
path-1000, star, random-50k) — labels exact-equal the DSU reference.

## Result

```
== connected-components: triton PASS   (all 6 spec cases)
PASS connected-components (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh connected-components`.
