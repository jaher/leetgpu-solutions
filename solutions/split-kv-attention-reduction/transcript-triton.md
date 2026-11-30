# Split-KV Attention Reduction — Triton (LeetGPU #128, medium)

Target: `python3 harness/test_phase2.py triton
split-kv-attention-reduction`
Result: **PASS, all 6 cases** (fp64 torch-verified spec,
`harness/specs2/split-kv-attention-reduction.py`).

## Design

- `_max_kernel[(H,)]` — m[h] = max over S of lse[s, h] (S ≤ 256
  lanes, one vector max).
- `_merge_kernel[(H, ceil(D/32))]` — w = exp(lse − m) per split
  (masked), z = Σw, acc = Σ w·pout[s, h, chunk] over S in 128-tiles,
  final divide.

## Bug found and fixed

- **Hardcoded lse stride**: the max kernel indexed
  `lse_ptr + offs*128 + h` (the max-heads constant from the
  constraints) instead of the runtime H — every case with H ≠ 128
  read garbage lse (NaN outputs). Fix: pass H as a runtime arg (the
  merge kernel already did).

## Notes

- -inf lse (empty split): exp(−inf − m) = 0 naturally drops out — no
  special-casing; the sentinel -1e30 on masked lanes behaves the same.
- S=1 is the identity; extreme ±100 lse spread exercises the shift.
- Statement example verified: head 0 equal lse → ½/½ weights →
  [2, 3]; head 1 ln3/1 → ¾/¼ → [3, 2].
