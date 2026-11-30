# Transcript — all-pairs-shortest-paths (PyTorch, GB10)

**Problem (#73, hard):** Floyd-Warshall, same contract.

## Design

The whole algorithm is N lines: per k,

```python
cand = ref[:, k:k+1] + ref[k:k+1, :]   # broadcast (N, N)
ref = torch.minimum(ref, cand)
```

fp64 intermediate (matches the reference), downcast once at the end.
IEEE inf semantics carry the no-edge algebra through the broadcast
add and elementwise min with zero extra code. The sequential k loop
issues N kernel launches — at N=512 that's 512 × O(N²) work, a few
seconds; at the statement's N=4096 cap it's still the correct
complexity O(N³) with full parallelism per step.

First try — no bugs.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh all-pairs-shortest-paths --skip-cuda
PASS all-pairs-shortest-paths (triton:PASS pytorch:PASS mojo:PASS )
```
