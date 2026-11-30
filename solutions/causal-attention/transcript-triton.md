# Transcript — causal-attention (Triton, GB10 / sm_121)

**Problem (#53, hard):** single-head causal SDPA —
softmax(masked(Q K^T/√d)) V with mask j > i → −inf (query i attends
keys 0..i). fp32, tol 2e-3 + 2e-3 rel. Perf shape M=5000 d=128.

## Design

Flash online softmax over key tiles, one program per query
row-block, with the causal mask applied PER TILE before the running
max/sum update:

```
sc = where(nmask & (rn <= rm[:, None]), sc, -inf)
```

and the tile loop bound is the BLOCK's causal limit
`hi = min((pm+1)*BM, M)` — tiles fully past the diagonal are never
loaded, so the work is naturally triangular (block 0 streams 1
tile, the last block streams M/BM tiles).

Row masking interacts with the causal test: masked rows (rm >= M)
compare `rn <= rm` true for all valid keys, but their qv is 0 and
their stores are masked — harmless. The `-inf` masked scores keep
exp under control via the running max (the #104 keep-condition
lesson: the causal test is a KEEP condition, `rn <= rm`, not a
drop form).

Tile sizes per BD as in #26 (32,64)/(32,32)/(8,32) with
num_stages=1 at BD > 128 for the 101 KB smem limit.

## Spec harness (`harness/specs2/causal-attention.py`)

fp64 full-matrix reference (tril mask + softmax), 777-prefilled
outputs, 10 cases mirroring the CUDA spec: both statement examples
(hand-checked 3.4898374 / 4.0 rows verified), M=1, partial blocks
M=2..5 (the #26 partial-block trigger), d=128, moderate M=256,
reduced perf M=1024. First-try logic.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh causal-attention --skip-cuda
PASS causal-attention (triton:PASS pytorch:PASS mojo:PASS )
```
