# Fused Mamba-2 SSD Scan — Triton (LeetGPU #154, hard)

Target: `python3 harness/test_phase2.py triton fused-mamba2-ssd-scan`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec,
`harness/specs2/fused-mamba2-ssd-scan.py`, tol 2e-3).

## Design

`_ssd_kernel[(batch, num_heads, head_dim)]` — thread per (b, h, p):
each thread owns state ROW p of the (head_dim, state_dim) state as a
BLOCK_N fp64 vector (N ≤ 128 fits one block) and walks the whole
sequence in-thread: stable softplus of dt + dt_bias (max(u,0) +
log(1+exp(−|u|))), decay = exp(A·delta), rank-1 update
S += delta·x[p]·B_t, readout acc = Σ S·C_t + D[h]·x[p], gate
silu(z), store per t. Grid exactly (B, H, P) — no over-provision.

## Notes

- The (P, N) state as a per-thread vector works because the whole
  recurrence is per-thread sequential; the state never leaves
  registers/L1 between steps.
- B/C loads are per (t, g) with g = h // (H/G) — the group-sharing
  rule; loads are masked on the N tail (other=0 keeps the S row
  clean since masked lanes contribute 0 to the C-dot too... careful:
  masked S lanes hold 0 only because Bv=0 keeps the update 0 there —
  decay·0 stays 0, and Cv=0 kills them in the dot regardless).
- dt-extreme case (+30, A = −16 and −0.01): softplus(30) = 30,
  decay = exp(−480) = 0 (flushes to zero) and exp(−0.3) ≈ 0.74 — the
  stable softplus avoids the exp overflow the naive form would hit at
  u ≈ 710.
- Statement example verified: y = [[0.8722605, 1.7445210],
  [0.2533656, −0.3655293], [1.7445210, −0.2533656]].
