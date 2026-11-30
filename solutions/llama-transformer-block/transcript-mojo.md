# Transcript — llama-transformer-block (Mojo 1.2.0, max.gpu, GB10)

**Problem (#93, hard):** same contract as an atomic-free kernel
chain: rmsnorm (thread per row, fp64), matmul_tb (thread per (m,n)
— W (N,K) row-major so `out[m,n] = sum_k in[m,k]·W[n,k]`), rope
(thread per pair slot with the per-head pair-base decode), causal
GQA attention (thread per (q-head, row), kv head = qhead//4, #53
three-pass template), swiglu, residual adds. Host reference: the
same chain serially in fp64.

## Bugs hit (draft stage, all fixed before first successful run)

1. **fp64 trig** — RoPE tables computed with fp32 cos/sin widened
   (the #39/#76 lesson); `pow(10000.0, -2c/64)` in fp64 is fine
   (no trig).
2. **Python-isms** — a `def dummy()` nested function and a
   `for cols in [512, 128]` list loop (with a conditional buffer
   pick) don't compile; unrolled into two explicit rope loops over
   q and k.
3. The weight-pointer slicing reuses the #74 pattern (`wp =
   dw.unsafe_ptr()`, Int32 offsets as kernel args to avoid the
   same-origin aliasing check).

## Verification

```
$ /tmp/p2env/bin/mojo solutions/llama-transformer-block/llama_transformer_block.mojo
case T= 4  kind= 0  ok (bad  0 )
case T= 1  kind= 0  ok (bad  0 )
case T= 16  kind= 1  ok (bad  0 )
llama-transformer-block mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh llama-transformer-block --skip-cuda
PASS llama-transformer-block (triton:PASS pytorch:PASS mojo:PASS )
```
