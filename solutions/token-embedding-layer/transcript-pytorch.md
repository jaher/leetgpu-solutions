# token-embedding-layer — PyTorch transcript

## Goal

LeetGPU #106 (medium), phase 2, pure-torch path: embedding + LayerNorm
on the GB10; `solve(...)` fills the pre-allocated (B, T, D) output. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

The reference chain: `tok_e[tok_ids.long()] + pos_e[pos_ids.long()]
.unsqueeze(0)`, mean/var over D (biased), rsqrt normalize, gamma/beta
affine, `out.copy_(...)`.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch token-embedding-layer` → PASS
(6 cases, 1e-4).

## Benchmarks (GB10, sm_121; B=32, T=512, D=768, 20-run mean)

| variant | time |
|---|---|
| triton row-per-program | 0.431 ms |
| pytorch gather + LN chain — kept | 3.431 ms |

## Teaching pass

- The eager chain materializes ~4 (B, T, D) tensors (sum, centered,
  normalized, affine) — 8× the fused kernel's traffic.
- Advanced indexing with int32 ids needs `.long()` — torch's embedding
  index dtype requirement.
