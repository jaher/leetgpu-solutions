# Transcript — fp4-matmul (PyTorch, GB10)

**Problem (#89, hard):** NVFP4 GEMM, same contract.

## Design

Dequantize both operands to fp64 (FP4 and E4M3 values are exact in
double), one fp64 GEMM, alpha after, downcast to fp16:

- Nibble unpack: `xb[:, 0::2] = FP4[(xb >> 4) & 0xF]`,
  `xb[:, 1::2] = FP4[xb & 0xF]` — strided assignment IS the
  even/odd interleave (no gather needed).
- E4M3 decode vectorized (sign/exp/man bit fields, `torch.where`
  for the subnormal branch), scales expanded with
  `repeat_interleave(16, dim=1)`.
- `x @ w.t()` in fp64; `y.copy_(... .to(torch.float16))`.

First try — no bugs (the Triton sign-bit and column-mask bugs were
tripped there first; the fp64 reference in the spec shares none of
that machinery).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh fp4-matmul --skip-cuda
PASS fp4-matmul (triton:PASS pytorch:PASS mojo:PASS )
```
