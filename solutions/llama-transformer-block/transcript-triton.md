# Transcript — llama-transformer-block (Triton, GB10 / sm_121)

**Problem (#93, hard):** pre-norm Llama block — RMSNorm (eps 1e-5,
no bias) → Q/K/V projections (weights (out,in) row-major →
`x @ W.t()`) → RoPE (pairs (c, c+32) WITHIN each 64-wide head) →
causal GQA (8 Q heads over 2 KV heads, K/V head = qhead//4) → W_O →
+res → RMSNorm2 → SwiGLU (gate/up 1408, down 512) → +res. Weights
2,819,072 floats, no biases. Tolerance 2e-3 + 2e-3.

## Design

Hybrid: custom Triton for RMSNorm (512 = pow2 ✓, thread per row,
fp32 two-pass ms = mean(z²)), RoPE (thread per pair slot: flat
decode `row = t/(cols/2)`, `p = t%(cols/2)`, `hb = (p//32)*64` —
the pair base resets PER HEAD, the #74/GQA layout subtlety),
causal GQA flash attention (one program per (q-head, row block),
`hkv = hq // 4`, the #53 kernel with grouped K/V strides), SwiGLU
elementwise; torch matmuls (`inmat @ W.view(N,K).t()`) for the six
GEMMs.

## Spec harness (`harness/specs2/llama-transformer-block.py`)

fp64 reference mirroring the CUDA harness (matmul_tb transpose
semantics, per-head RoPE, causal GQA, SwiGLU), 5 cases: T=4,
T=1, offset-x (mean 12, non-trivial RMSNorm scales), moderate
T=256, reduced perf T=512. RoPE tables per the standard
10000^(−2c/64)·t theta.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh llama-transformer-block --skip-cuda
PASS llama-transformer-block (triton:PASS pytorch:PASS mojo:PASS )
```

First-try logic (one draft cleanup: an accidental double-RoPE of K
in the PyTorch variant caught in review before running — the
verified file ropes K exactly once).
