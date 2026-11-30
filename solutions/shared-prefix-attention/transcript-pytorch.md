# PyTorch Transcript — Shared-Prefix Cascade Attention (LeetGPU #88)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): two-path merge with the
log-sum-exp trick.

## Design

Prefix path vectorized over all (b, h, query) at once: scores
einsum('bhld,hpd->bhlp'), stable max, unnormalized pp/op. Suffix path:
einsum('bhld,bhud->bhlu') with a tril causal mask. Merge: m =
max(m_p, m_s); num = op·e^{mp−m} + os·e^{ms−m}; den = Σpp·e^{mp−m} +
Σps·e^{ms−m}; output = num/den — the standard two-segment softmax
merge, mathematically identical to the reference's concatenated-key
softmax. P=0 handled with −inf prefix max and empty pp.

## Development

### Attempt 1: passed first try

All 10 spec cases pass; the statement example verified when the spec
was written (seq0 [[3,4],[4,5]], seq1 [[1.0,1.3333],[0.75,1.0]]).

## Result

PASS all 10 shapes. Files:
solutions/shared-prefix-attention/pytorch.py. Verified with
harness/test_phase2.py pytorch shared-prefix-attention.
