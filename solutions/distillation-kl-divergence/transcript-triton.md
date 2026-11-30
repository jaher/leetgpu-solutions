# Distillation KL Divergence — Triton (LeetGPU #150, medium)

Target: `python3 harness/test_phase2.py triton
distillation-kl-divergence`
Result: **PASS, all 8 cases, first try** (fp64 torch-verified spec,
`harness/specs2/distillation-kl-divergence.py`).

## Design

One program per row, three passes over V in 1024-lane tiles, fp64,
numerically stable:

1. Row maxes m_a, m_b of the T-scaled logits.
2. LSE_a = m_a + log Σ exp(a − m_a), same for b (shifted exp makes
   ±500/T safe).
3. kl = Σ p·(a − b) + LSE_b − LSE_a — algebraically identical to
   Σ p(log p − log q) since log p = a − LSE_a and Σ p = 1:

   Σ p·(a − LSE_a − b + LSE_b) = Σ p(a−b) − LSE_a + LSE_b.

The p-recompute per tile uses the final LSEs (third pass).

## Notes

- The identity form avoids materializing log p / log q per element
  separately — one fused multiply per tile.
- Both statement examples verified: 1.1504 (T=1) and 0.3202 (T=2);
  the uniform second row gives exactly 0.
- Extreme case (±500 logits at T=1) exercises the shifted-exp path.
