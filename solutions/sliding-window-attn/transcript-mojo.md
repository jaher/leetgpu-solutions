# Transcript — sliding-window-attn (Mojo 1.2.0, max.gpu, GB10)

**Problem (#59, hard):** sliding-window SDPA, same contract. One
THREAD per query row, three passes over the clamped window (rowmax,
denominator in its OWN pass — the #80 lesson, output with scores
recomputed); fp64 accumulation. The #102 varlen template with the
causal prefix [0, m] swapped for the clamped window
[max(0,m−w), min(M−1,m+w)] — nothing else changes.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/sliding-window-attn/sliding_window_attn.mojo
case M= 2  d= 4  w= 1  kind= 0  ok (bad  0 )
case M= 1  d= 8  w= 4  kind= 1  ok (bad  0 )
case M= 4  d= 8  w= 32  kind= 1  ok (bad  0 )
case M= 16  d= 7  w= 3  kind= 1  ok (bad  0 )
case M= 16  d= 128  w= 32  kind= 1  ok (bad  0 )
case M= 256  d= 64  w= 16  kind= 2  ok (bad  0 )
sliding-window-attn mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh sliding-window-attn --skip-cuda
PASS sliding-window-attn (triton:PASS pytorch:PASS mojo:PASS )
```

First try — no bugs.
