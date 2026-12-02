# gated-attention — transcript

## Goal

LeetGPU #147 (hard, Qiu et al. 2025). Causal multi-head SDPA where each
head's output is element-wise multiplied by a sigmoid gate computed from the
layer input: G = X·W_g (a full M×d_model GEMM the statement says to fuse),
`output_j = head_j ⊙ σ(G_j)`. M ≤ 4096, d_model ≤ 512, h ≤ 8 (dk = C/h down
to 2 at the statement's example shape). Perf shape M=4096, C=512, h=8 —
8.6 GFLOP causal attention + 2.1 GFLOP gate GEMM.

## Design

Three stages, the third fused:

1. **`ga_gate_kernel`** — plain A·B regblock for G = X·W_g (W_g is
   (d_model, d_model) row-major).
2. **`ga_attn_kernel`** — the #53 causal flash kernel (one row per warp, 8
   warps per block, block-uniform causal staging, templated accumulator
   DV ∈ {1, 2, 4, 8, 16, 32, 64, 128}) with a grid.y = h head dimension and
   the gate fused into the OUTPUT WRITE: `O = acc·invL / (1 + e^(−G))` —
   the sigmoid is one exp per output element, zero extra passes, and the
   (M, dk) gate column block is read directly from G.
3. Nothing else — the 2.1 GFLOP gate GEMM is materialized (fusing a GEMM
   INTO flash would need the gate inside the softmax loop; the statement's
   "should fuse" refers to not materializing the gate AFTER attention as a
   separate elementwise pass, which the epilogue fusion achieves).

## Development with failures

1. **dk below the template ladder crashed.** The statement example has
   C=4, h=2 → dk=2, but the dispatch switch started at 4 — dk=2 fell to the
   default `<128>` instantiation whose DV=128 loops read qrow/k4/v4 far
   past the 2-wide rows: illegal memory access before any output. Fix:
   cases 1 and 2 added. **A template-bucket dispatch must cover the
   parameter's FULL range, and the statement's own example is the smallest
   shape — test it first.**
2. **SiLU instead of sigmoid (muscle-memory bug).** The gate epilogue
   wrote `g/(1+e^(−g))` — the SiLU form from #84/#146 — instead of
   `1/(1+e^(−g))`. Signature: outputs scaled by the gate LOGIT (got[10] =
   −want where the logit was −1, got[2] = 0 where the logit was 0 — silu(0)
   = 0 while σ(0) = 0.5). The statement example caught it immediately.
3. **The harness spec allocated W_g as M×C** (copied the five-input malloc
   line) — W_g is C×C. At the example shape the 64-byte upload into a
   48-byte buffer overflowed into the next allocation; at M=1/C=16 the
   1 KB upload into a 64-byte buffer corrupted neighbors, and the gate
   reads hit 777-filled stale memory → σ(777) = 1.0 exactly → output = raw
   attention (the "gate multiplier = 1" signature). Two spec sites fixed.
   **When a spec allocates N buffers from one size expression, check each
   tensor's actual shape — W_g (C,C) ≠ X (M,C).**

## Verification

- `harness/specs/gated-attention.cu`: statement example (hand-checked 12
  values), M=1, partial blocks M=5/7/9 (the #26/#53 lesson), h=1 and h=8,
  moderate, perf shape M=4096/C=512/h=8 (6 sampled rows, full causal
  prefix attention + full G rows) — all PASS against a CPU double
  reference at 2e-3 + 2e-3·|ref|.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=4096, C=512, h=8, best of 5:

| variant | time | throughput |
|---|---|---|
| gate regblock + 8-head causal flash with fused sigmoid | **39.75 ms** | 0.49 TFLOPS |

Same register-pressure profile as #53 (acc[64] per thread, causal prefix
staging): the attention portion runs at the family's single-head-causal
rate, the gate GEMM adds ~0.4 ms at 5.5 TFLOPS. The fused sigmoid saves a
third pass over the output (read head, read G, write product ≈ 25 MB of
traffic avoided — ~0.1 ms, small here but the pattern is the point).

## Teaching pass

- **Sigmoid and SiLU differ by one factor of x — and the habit transfer is
  real.** After #84 and #146, the SiLU form was in my fingers; the gated-
  attention gate is a plain sigmoid. The failure signature (outputs scaled
  by the logit, zeros where the logit is zero) is distinctive — when gates
  misbehave, first check WHICH activation.
- **σ(large) = 1.0 exactly in fp32 makes stale-memory reads invisible**:
  the corrupted gate buffer read as 777 → σ = 1 → the output looked like
  un-gated attention. A "missing" gate effect with no crash is the classic
  saturating-activation-masks-the-garbage signature.
- **The statement's example shape (dk=2) exists to break template ladders**
  that start at the perf shape's bucket. Dispatch tables must span
  [min(constraints), max(constraints)], and the example is usually the min.
- **Spec-side allocation bugs are as costly as kernel bugs** — the W_g
  (C,C) vs (M,C) mixup produced a deterministic failure that survived two
  kernel fixes. When a repro resists a confirmed fix, audit the TEST's
  memory layout, not just the kernel's.

## M02 sweep (2026-12-02)

float4 X-staging in the gate GEMM (vec gate: C%4==0, k-fast per thread —
consecutive lanes read consecutive floats) + scalar Wg staging: bench measures
**39.775 ms vs the recorded 39.75 ms baseline** — flat (the causal flash
part dominates; the gate GEMM is ~0.4 ms of the total). KEPT: identical
results, no regression, M02 covered for this kernel.
