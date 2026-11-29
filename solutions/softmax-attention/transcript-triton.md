# softmax-attention — Triton transcript

## Goal

LeetGPU #6 (medium), phase 2, Triton path: single-head fp32 attention —
`out = softmax(Q Kᵀ/√d, dim=1) V`, M=512 queries, N=256 keys, d=128.
atol=rtol=1e-4.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Fused flash-style kernel: one program per BM query rows; the K/V loop
maintains the online softmax (running max m_i, sum l_i, rescaled
accumulator) — no (M, N) attention matrix materialized. ieee tl.dot
for both the score and PV products (fp32 inputs, 1e-4 tolerance — the
tf32 default fails, same as the fp32 matmul).

## Development

First config (64×64×128) exceeded the 101 KB smem limit
(OutOfResources: 180 KB required) — dropped to 32×32×128 (fits), swept:
32×32 s2: 0.0509 ms; 32×32 s3: **0.0476 ms** ← kept; 32×64: 0.0570;
64×32: 0.1040. The masked-score `tl.where(nmask, s, -inf)` keeps tail
keys out of the softmax (the phantom-lane lesson applied).

## Verification

`python3 harness/test_phase2.py triton softmax-attention` → PASS (4
cases: the identity-Q/K statement example, 4×4×8, 64×32×16, and the
512×256×128 perf shape, 1e-4).

## Benchmarks (GB10, sm_121; M=512, N=256, d=128, 50-run mean)

| variant | time |
|---|---|
| pytorch matmul-softmax-matmul | 0.0259 ms |
| triton flash 32×32×128 s3 | 0.0476 ms |

At this small shape cuBLAS's two GEMMs + fused softmax beat the custom
flash kernel (launch-bound); the flash structure wins at longer
sequences (established in the phase-1 attention family).

## Teaching pass

- Online softmax in Triton: `m_new = max(m_i, max(s)); p = exp(s −
  m_new); l = l·α + Σp; acc = acc·α + P·V` — the canonical flash
  recurrence, one K-tile at a time.
- ieee dot doubles the score-matrix cost vs tf32 but is required at
  1e-4; at fp16/bf16 precisions tensor cores are legal.
- Smem budget: BM×BD + BN×BD tiles at BD=128 need ≤101 KB — 64×64
  blows it (2×180 KB), 32×32 fits with stages=3.
