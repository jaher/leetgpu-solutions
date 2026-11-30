# Transcript — ssm-selective-scan (Mojo 1.2.0, max.gpu, GB10)

**Problem (#94, medium):** same contract. Thread-per-(b, d) with the
N-wide state in a (B·D, N) fp64 scratch buffer (Mojo 1.2 has no
register arrays — one owner per row, no atomics). Per step: abar =
exp(delta·A) recomputed in fp64, state fold, C-dot + skip·u written
directly. fp64 accumulation matches the reference.

## Bugs hit

1. **Param shadowing** — the B-matrix kernel parameter `b` shadowed
   the decoded batch variable `b = bd // D`; renamed the param `bm`.
2. **Grid-oversubscription guard wrong** (`bd < 65536 * Int(D)`):
   the launch is ceil(B·D/256)×256 threads, so threads bd ≥ B·D ran
   and scribbled hbuf rows out of bounds — b=0's state corrupted
   from t=5 onward (401/720 bad at B=2 T=30). The guard must be
   `bd < B*D` — the #105 g<G lesson (missing/tautological guard
   lets phantom threads corrupt neighbors). Small cases passed
   because B·D ≤ 256 threads masked the OOB into the same
   allocation's tail.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/ssm-selective-scan/ssm_selective_scan.mojo
case B= 1  T= 1  D= 1  N= 4  kind= 0  ok (bad  0 )
case B= 1  T= 4  D= 4  N= 4  kind= 1  ok (bad  0 )
case B= 2  T= 4  D= 4  N= 4  kind= 2  ok (bad  0 )
case B= 2  T= 30  D= 12  N= 4  kind= 0  ok (bad  0 )
case B= 2  T= 128  D= 32  N= 16  kind= 0  ok (bad  0 )
case B= 4  T= 256  D= 64  N= 16  kind= 0  ok (bad  0 )
ssm-selective-scan mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh ssm-selective-scan --skip-cuda
PASS ssm-selective-scan (triton:PASS pytorch:PASS mojo:PASS )
```
