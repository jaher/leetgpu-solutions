# Fused AdamW — Triton (LeetGPU #127, medium)

Target: `python3 harness/test_phase2.py triton fused-adamw`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec,
`harness/specs2/fused-adamw.py`).

## Design

One fused elementwise kernel, BLOCK=1024 lanes: decoupled weight
decay on the PRE-update params (`p *= 1 − lr·wd`), moment updates
`m = β1·m + (1−β1)·g`, `v = β2·v + (1−β2)·g²`, bias-corrected
adaptive step `p −= lr·(m/(1−β1^t))/(√(v/(1−β2^t)) + eps)` — all
fp64, all three buffers stored back in place in the same pass (the
"fused" of the title: one read/write round instead of four).

## Notes

- The bias-correction denominators are computed host-side (fp64
  scalars, `1 − β^t` with t up to 100000 — no in-kernel pow needed).
- Order matters: decay uses the pre-update θ, exactly as stated.
- Statement examples verified: [0.9, −0.9] and 0.899.
