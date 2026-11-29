# vector-addition — PyTorch transcript

## Goal

LeetGPU #1 (easy), phase 2, pure-torch path: C = A + B on the GB10,
`solve(a, b, c, n)` fills the pre-allocated `c`. No custom CUDA.

## Toolchain gate

torch 2.14.1+cu130 pip wheel (aarch64), CUDA 13.0; device NVIDIA GB10,
capability (12,1); `torch.randn(1024, 1024, device='cuda') @ matmul`
verified with correct numerics. Environment: uv CPython 3.11.18 at
/tmp/p2env (system python has no pip and no Python.h; see the triton
transcript for the full gate history).

## Design

One line: `torch.add(a, b, out=c)` — the out= form fills the caller's
buffer exactly like the CUDA solve (no allocation), and dispatches to
cuBLAS-adjacent elementwise kernels already tuned for sm_121. No fused
or manual alternative can beat the library on a pure-bandwidth op.

## Development

Single pass — the op is a library call. The only decision was out= vs
c.copy_(a+b): out= avoids the intermediate tensor entirely.

## Verification

`python3 harness/test_phase2.py pytorch vector-addition` → PASS (5 cases:
n=1, 3, 1023, 4096, 25M; exact equality).

## Benchmarks (GB10, sm_121; N=25M, 20-run mean after 3 warmups)

| variant | time | effective bandwidth |
|---|---|---|
| torch.add(a, b, out=c) | 1.283 ms | 234 GB/s |
| triton BLOCK=1024 | 1.296 ms | 231 GB/s |
| CUDA v1 scalar (phase-1) | 1.2913 ms | 232 GB/s |

234 GB/s — slightly above the CUDA scalar kernel, at the DRAM streaming
peak. This is the floor for a 3-tensor elementwise op.

## Teaching pass

- `out=` is the torch idiom for the CUDA "write into the provided
  buffer" contract — no allocation, no copy-back.
- For memory-bound elementwise ops the library kernel IS the optimal
  kernel; custom code (Triton or CUDA) can only match, not beat it.
- torch.add with out= on same-dtype device tensors dispatches to a
  single elementwise kernel — no hidden intermediate.
