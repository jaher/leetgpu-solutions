# Kimi Delta Attention — Triton (LeetGPU #120, medium)

Target: `python3 harness/test_phase2.py triton kimi-delta-attention`
Result: **PASS, all 7 cases** (fp64 torch-verified spec,
`harness/specs2/kimi-delta-attention.py`).

## Design

The recurrence is sequential over t; parallelism comes from the batch
axis. One program per batch owns the whole d×d state as a (BD, BD)
fp64 register block (BD=128 covers d ≤ 128):

    S = S * a[:, None]                    # Diag(alpha) S (row scale)
    kS = tl.sum(k[:, None] * S, axis=0)   # k^T S  (post-decay!)
    S = S - beta * k[:, None] * kS[None, :]   # delta correction
    S = S + beta * k[:, None] * v[None, :]    # insert
    o = tl.sum(S * q[:, None], axis=0)    # o_i = Σ_j S[j, i] q[j]

## Bugs found and fixed

1. **q broadcast axis**: `o = tl.sum(S * q[None, :], axis=0)` weights
   by the COLUMN index (q[i]) instead of the row index (q[j]) — the
   statement example made it obvious (o1 = [1, 0] instead of [1, 2]).
   Fix: `q[:, None]`. Verified the exact op sequence in a torch
   simulation before touching the kernel.
2. **Decay-then-delta ordering (spec bug)**: the reference computed
   `S*a − beta·k·(k^T S) + …` in one expression — but Python's RHS
   evaluation uses the PRE-decay S in the k^T S term, while the
   formula `(I − βkk^T)·Diag(α)·S` applies the correction to the
   DECAYED state. The kernel was right; the spec (and pytorch.py,
   which had copied the same line) needed `Sd = S*a[:,None]` split
   out. The small per-step divergence (0.013 at t=2, growing) in the
   alpha<1 multi-step cases isolated it.

## Notes

- Zero K rows (k_t = 0 allowed) work: k[:, None] inserts nothing and
  the delta correction is 0.
- beta=0 → pure decay, output stays 0 (state never populated).
