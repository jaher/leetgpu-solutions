# Transcript — radix-sort (PyTorch, GB10)

**Problem (#36, hard):** ascending uint32 sort, out-of-place,
radix mandated.

## Design

True 4-pass LSD radix in key space, vectorized:

- `d = (src >> shift) & 255` per pass; histogram via
  `scatter_add_` on ones into a 256-bin int64 tensor; bases from
  `cumsum - self`.
- The stable scatter uses `torch.argsort(d, stable=True)`: the
  stable rank of element i (its position in the digit-sorted order)
  IS `base[d_i] + same-digit-before-me`, because the stable sort
  orders by (digit, index). So `dst[rank] = src` in one gather-free
  scatter.

## Bugs hit

1. **Double-counted base**: the first draft computed
   `pos = base[d] + rank` — but the stable argsort rank already
   includes the base (all smaller-digit elements precede element i
   in the stable order). Positions ran past N → device-side assert
   (`index out of bounds`) on the very first case. Fix:
   `pos = rank` outright. The failure signature (async assert
   reported at the NEXT torch op, `check()`) matches the known
   CUDA-async-error trap.

## Spec harness

Same spec as Triton (8 cases, out-of-place exact compare).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh radix-sort --skip-cuda
PASS radix-sort (triton:PASS pytorch:PASS mojo:PASS )
```
