# PyTorch Transcript — Grouped Query Attention (LeetGPU #80, medium)

## Goal

Phase-2 pure-PyTorch port of GQA (no custom CUDA): same semantics —
query head h attends to kv head `h // groups`, full softmax attention
over S keys, scale 1/√D, fp32.

## Design

The whole solve is five tensor ops: reshape to (heads, S, D), expand
kv heads with `repeat_interleave(groups, dim=0)` (matches the h//groups
mapping exactly — tile would NOT: it cycles kv heads across query heads
in the wrong order), scores via `einsum('hsd,htd->hst')` divided by
√D, `torch.softmax(dim=-1)`, output via `einsum('hst,htd->hsd')`,
written with `out.copy_(res.view_as(out))`. fp32 matmul default is
'highest' in torch 2.14, so no tf32 worries (unlike conv).

## Development

### Attempt 1: passed first try

The einsum+repeat_interleave form matched the fp64 reference at 1e-4 on
all 10 shapes immediately. The same expression is used (in fp64) inside
the spec's check(), cross-validated against a manual per-head loop when
the spec was written.

## Result

PASS all 10 shapes. Files: solutions/grouped-query-attention/pytorch.py.
Verified with harness/test_phase2.py pytorch grouped-query-attention.
