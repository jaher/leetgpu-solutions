# Transcript — gpt2-block (Triton, GB10 / sm_121)

**Problem (#74, hard):** pre-norm GPT-2 decoder block (d_model 768,
12 heads × 64, ffn 3072): LN1 → QKV → 12-head NON-causal SDPA →
attn proj → +residual → LN2 → fc + GELU(tanh) → proj → +residual.
Weight buffer packed per the statement table. Tolerance 2e-3 + 2e-3.

## Design

Hybrid pipeline — custom Triton kernels where elementwise/reduction,
torch matmuls for the GEMMs (fp32 `highest` precision is safe: the
tolerance is an fp32-chain class):

- `_ln_kernel` — thread per row over C=768. **C is NOT a power of
  two**, so the column range is 1024-wide with masked loads;
  masked lanes contribute `other=0` to the sums (mean/var stay
  exact — the zero-identity survives because both the sum and the
  count are explicit).
- `_attn_kernel` — one program per (head, 32-row block), flash
  online softmax over all T (non-causal), Q/K/V as column slices of
  the packed (T, 2304) QKV at `h*64 / 768+h*64 / 1536+h*64`, scale
  0.125 (dk=64). The #53 kernel minus the causal mask.
- `_gelu_kernel` — tanh form via `tanh(z) = 1 − 2/(exp(2z)+1)`.
- GEMM+bias: `x @ W.view(K,N) + b` with the weight buffer sliced at
  the statement offsets.

## Bugs hit

1. **`tl.arange(0, C)` with C=768** — arange requires a power of
   two. 1024-wide masked column range (see above).
2. **Module globals in kernels** — `DK`/`C` referenced inside the
   @jit function fail ("Cannot access global variable ... from
   within @jit'ed function"); inlined the literal offsets.

## Spec harness (`harness/specs2/gpt2-block.py`)

fp64 reference (same pipeline, per-head column slices), 5 cases
mirroring the CUDA spec: tiny T=4, single token, offset-x (mean 12,
LN statistics exercise), moderate T=256, reduced perf T=512.
Weights ~N(0, 0.15) with LN gamma=1/beta=0 (the CUDA fill_weights).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh gpt2-block --skip-cuda
PASS gpt2-block (triton:PASS pytorch:PASS mojo:PASS )
```
