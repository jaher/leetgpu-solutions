# Transcript — linear-attention (Triton, GB10 / sm_121)

**Problem (#56, hard):** O = phi(Q)(phi(K)^T V) / (phi(Q) · sum_j
phi(K_j)) with phi = ELU+1 elementwise (x+1 if x>0 else exp(x)).
M ≤ 10000, d ≤ 128; perf shape M=10000 d=128. Tolerance 2e-3 +
2e-3 rel.

## Design

The associativity trick (O(M d²) instead of O(M² d) softmax), three
kernels:

1. `_phi_kernel` — elementwise ELU+1 on Q and K in one launch
   (fp32; the exp branch uses tl.exp on fp32, matching the
   reference's fp64-within-2e-3 tolerance).
2. `_kv_ks_kernel` — one program per column c: ksum[c] accumulated
   over M rows in fp64, then KV[k, c] for all k in fp64 (BK=1024
   row chunks). fp64 is mandatory — M up to 10000-term reductions
   must match the fp64 reference at 2e-3, and the phi(K) values in
   the [-100,100] extreme case reach ~101 magnitudes where fp32
   accumulation drifts.
3. `_out_kernel` — one program per query row: den = phiQ·ksum
   folded first, then num[c] per column as a scalar d-loop over
   KV[:, c], divide, store. d ≤ 128 keeps the O(d²) row work a
   scalar fold (register-resident, no tiles needed).

## Bugs hit

None — the first draft's out-kernel cruft (a leftover placeholder
loop) was removed before first run.

## Spec harness (`harness/specs2/linear-attention.py`)

fp64 reference (`Kp.t() @ V`, `Kp.sum(0)`, `Qp @ KV / (Qp @ ksum)`),
777-prefilled outputs, 9 cases mirroring the CUDA spec: both
statement examples (hand-checked 2.8461537 / 4.0 rows verified),
M=1, negative-dominant K (exp branch near 0), full-range extremes
[-100,100], odd d=7, d=128, moderate M=512, reduced perf M=2048.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh linear-attention --skip-cuda
PASS linear-attention (triton:PASS pytorch:PASS mojo:PASS )
```
