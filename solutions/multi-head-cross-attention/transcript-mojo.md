# Transcript — multi-head-cross-attention (Mojo 1.2.0, max.gpu, GB10)

**Problem (#26, hard):** non-causal SDPA, same contract. One THREAD
per (head, query row) — flat (H*M)-thread grid decoded as
`hd = t // M, m = t % M` — running the #102 varlen three-pass
attention over the FULL key range (rowmax pass, denominator pass in
its OWN pass — the #80 lesson, output pass with scores recomputed).
fp64 accumulation; odd D supported by the scalar fold.

## Bugs hit

1. **Head-count guard wrong** (`hd < HD` instead of `hd < H`): the
   flat grid launches ceil(H*M/256)*256 threads; bogus threads with
   hd = H..H*D-1 passed the guard and race-wrote other rows'
   outputs (visible as 89/136 bad elements at H=2 D=7; the two
   smallest cases passed by race luck). The guard must test the
   DECODED AXIS's COUNT — the #90 batch-axis lesson in attention
   form: grid size, guard, and decode must all agree on what an axis
   means.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/multi-head-cross-attention/multi_head_cross_attention.mojo
case M= 2  N= 3  H= 2  D= 2  ok (bad  0 )
case M= 1  N= 1  H= 2  D= 4  ok (bad  0 )
case M= 8  N= 16  H= 2  D= 7  ok (bad  0 )
case M= 4  N= 8  H= 8  D= 32  ok (bad  0 )
case M= 16  N= 32  H= 2  D= 64  ok (bad  0 )
multi-head-cross-attention mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh multi-head-cross-attention --skip-cuda
PASS multi-head-cross-attention (triton:PASS pytorch:PASS mojo:PASS )
```
