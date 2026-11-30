# Parallel Merge — PyTorch transcript (LeetGPU #71)

**Spec**: merge sorted A, B into sorted C, exact, A-first ties.

## Implementation

`torch.argsort(cat([a, b]), stable=True)` — the inputs are each sorted
and A occupies the first block of the concatenation, so a STABLE sort
keeps A elements before B elements on exact ties: precisely the
reference merge's A-first rule (verified element-identical against a
manual merge on the small cases). `copy_` into the out buffer. All 5
spec cases pass.

## Result

```
== parallel-merge: pytorch PASS        (all 5 spec cases)
PASS parallel-merge (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh parallel-merge`.
