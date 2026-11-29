# simple-inference — PyTorch transcript

## Goal

LeetGPU #41 (easy), phase 2, pure-torch path: `out = model(input)` on
the GB10; `solve(inp, model, out)` fills the pre-allocated `out`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`with torch.no_grad(): out.copy_(model(inp))` — the module call IS the
solution; copy_ fills the caller's buffer (F.linear has no out=).
no_grad avoids autograd bookkeeping on the forward.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch simple-inference` → PASS (7
cases, 1e-5 tolerance — the reference is the same module call, so this
is exact in practice).

## Benchmarks (GB10, sm_121; batch 1000, 512→256, 50-run mean)

| variant | time | throughput |
|---|---|---|
| F.linear (cuBLAS, allocates) | 0.0329 ms | 7.96 TFLOPS |
| pytorch linear + copy_ | 0.0372 ms | 7.05 TFLOPS |
| triton 64×128×32 ieee | 0.0515 ms | 5.09 TFLOPS |

## Teaching pass

- The library linear (cuBLAS) is the fastest correct path on this
  launch-bound shape — 1.5× the best custom Triton kernel.
- The copy_ tax is 13% here (0.0329 → 0.0372 ms); on larger outputs it
  washes out.
