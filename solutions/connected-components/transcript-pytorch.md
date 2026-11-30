# Connected Components — PyTorch transcript (LeetGPU #79)

**Spec**: label[v] = min vertex ID in v's component; exact.

## Implementation

Min-label diffusion (label propagation): labels init to vertex ids;
each round, `mn = min(labels[src], labels[dst])` then two
`scatter_reduce_(..., reduce="amin")` calls push the min to both
endpoints; iterate until `torch.equal` reports no change, then a full
pointer-jumping loop collapses chains to roots. Exact integer labels;
converges in O(diameter) rounds (random-50k: ~6; path-1000: ~1000
cheap rounds).

All 6 spec cases pass, exact-equal to the DSU reference.

## Result

```
== connected-components: pytorch PASS  (all 6 spec cases)
PASS connected-components (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh connected-components`.
