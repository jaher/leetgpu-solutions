# Speculative Tree Attention — Triton (LeetGPU #132, hard)

Target: `python3 harness/test_phase2.py triton speculative-tree-attention`
Result: **PASS, all 6 cases** (fp64 torch-verified spec,
`harness/specs2/speculative-tree-attention.py`).

## Design

`_treeattn_kernel[(128 * H,)]` — thread per (i, h) with `i = t % 128`,
`h = t // 128`, guarded by `if i < T`. The ancestor chain of node i is
walked ON DEVICE (`p = parents[i]; while p >= 0`) into a (128,)
membership bitmap over tree nodes plus the node i itself; two passes
over the attention set — the P context positions, then the chain
members (tested through the bitmap) — max first (fp64), then z + the
D-wide V-accumulator; final divide. Scale 1/√D; fp32 I/O, fp64
accumulation; scalar loop-carried state via `tl.zeros((), ...)` /
`tl.full((), ...)`.

## Debugging story (this one had a two-headed bug)

1. **NaN on T=1 (case 1) — missing `i < T` guard.** The grid is fixed
   at 128·H threads with `i = t % 128`; threads with i ≥ T loaded
   garbage q and walked garbage parent chains. Fix: one `if i < T:`
   around the whole body.
2. **Garbage parents in spec cases 2 and 5 — same root cause.** The
   harness calls `cases()` ONCE before the case loop, so all six
   cases' tensors are already allocated when case 1 runs. The unguarded
   threads' wild chain walks (reads at `par_ptr + <float bit pattern>`)
   scribbled over neighboring GPU allocations — the freshly-built
   `torch.arange(-1, T-1, ...)` parents of the NEXT case. The spec
   construction code was never wrong; standalone `cases()` in a fresh
   process printed perfect parents for every case. Fixing the guard
   fixed the spec too.

## Notes

- `cnt` is accumulated but unused (leftover scaffolding from the
  list-style chain); harmless.
- Chain membership as a bitmap avoids per-thread dynamic-index arrays
  (Triton needs the `tl.where(arange == p, 1, mem)` fold; no
  scatter-to-local-array in this Triton).
- Statement example verified: [[1.6605, 1.3395], [1.4011, 1.5989],
  [2.0, 1.1978]].
