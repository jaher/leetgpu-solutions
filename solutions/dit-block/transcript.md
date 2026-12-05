# dit-block — transcript

## Goal

LeetGPU #116 (hard). One adaLN-Zero DiT block: per-sample conditioning c
produces six 512-wide modulation vectors (γ_msa | α_msa | g_msa | γ_mlp |
α_mlp | g_mlp) via SiLU(c)·W_adaᵀ + b_ada, broadcast over the sample's
seq_len tokens. LN has NO learned affine (eps 1e-6); modulation scales by
(1 + α); 8-head non-causal attention (dk=64); GELU-tanh MLP (2048 hidden).
Weights (out, in) row-major — the A·Bᵀ regblock. B ≤ 16, T ≤ 4096; perf
shape B=4, T=1024 (~34 GFLOP).

## Design

The llama/gpt2-block kernel set plus an adaLN prologue and gated residuals:

1. **`dit_adaln_kernel`** — block per sample: 3072 output dots of 512 each
   (SiLU applied to c inline), thread-strided.
2. **`dit_lnmod_kernel` / `dit_lnmod2_kernel`** — block per token: LN with
   double stats (no affine), then `(1+α[sample])·x̂ + γ[sample]`; the sample
   index is token/T. Two kernels because the msa and mlp slices sit at
   different mod offsets (γ at 0/1536, α at 512/2048).
3. **`dit_gemm_tb_kernel`** — A·Bᵀ regblock with bias (QKV, W_o, W_fc2).
4. **`dit_gemm_gelu_kernel`** — regblock + GELU-tanh epilogue (fc1).
5. **`dit_attn_kernel`** — the #74 flash kernel per (batch, head): Q/K/V at
   column offsets 0/512/1024 of the (B·T, 1536) QKV buffer, head offset
   b·T·1536 + h·64, output at b·T·512 + h·64 + m·512. Non-causal.
6. **`dit_scaleadd_kernel`** — out = x + g[b]⊙y with the gate base passed
   per branch (mod+1024 for g_msa, mod+2560 for g_mlp).

## Development with failures

1. **Gate indexing double-counted the sample stride.** The residual-gate
   kernel read `g[b·512 + col]` — treating the modulation buffer as
   (B, 512) — but mod is (B, 3072): sample 1's g_msa lives at
   mod[3072 + 1024], not mod[1024 + 512]. Sample 0 (b=0) was always correct
   (both formulas give offset 1024), so the failure signature was
   "multi-sample cases fail, single-sample passes" — the B=2/T=1 case
   isolated it immediately. Fix: the caller passes the slice base and the
   kernel indexes `g[b·3072 + col]`. **Broadcast tensors with per-sample
   rows must use the PARENT tensor's row stride (3072), not the slice
   width (512) — the slice offset and the row stride are independent
   numbers.**
2. **A debug probe reproduced the same class of bug from the other side**:
   my first CPU reference read W_ada at the b_ada offset (1572864), producing
   a false "kernel mod is wrong" signal. Two wrongs disagreed; the harness
   reference (correct offsets) was the arbiter. When probe and kernel
   disagree, verify the PROBE's offsets against the statement table before
   trusting either.

## Verification

- `harness/specs/dit-block.cu`: statement example shape (B=1, T=4), B=2/T=1
  (the multi-sample broadcast trigger), B=3/T=8, moderate B=2/T=64, perf
  shape B=4/T=1024 (full per-sample reference for b=0 on 4 sampled tokens
  spanning the sequence) — all PASS against a CPU double reference at
  2e-3 + 2e-3·|ref|.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at B=4, T=1024, best of 5:

| variant | time | throughput |
|---|---|---|
| adaLN + LN-mod + 3 regblocks + 32 flash launches + gated residuals | **25.24 ms** | 1.36 TFLOPS |

Stage budget: GEMMs ≈ 25.7 GFLOP at ~5.5 TFLOPS ≈ 4.7 ms; attention 8.6
GFLOP across 32 sequential head launches ≈ 8 ms; the adaLN prologue is
4 samples × 3072 dots = negligible; the LN/modulate/residual passes are
bandwidth-trivial. The gap to the GEMM rate is the 32 serialized flash
launches (B·H = 32 at the perf shape) — a fused grid.z = (B·H) launch is
the documented next step. 25 ms is inside family range (llama block 13.3
ms at half the tokens; this has 2048-wide MLP + adaLN).

## Teaching pass

- **adaLN-Zero replaces learned affine with predicted affine — the kernel
  structure is unchanged, the parameter SOURCE changes.** LN itself has no
  γ/β; the modulate step is a separate elementwise pass with per-sample
  (not per-token, not per-layer) parameters. Getting the broadcast stride
  right is the only new failure surface.
- **(1 + α) scaling is zero-init-friendly** (α=0 → identity modulation,
  the adaLN-Zero paper's whole point) — and a test case with c near zero
  would pin it; the udc(−2, 2) conditioning exercises both signs.
- **The multi-sample broadcast bug pattern**: pass 1's slice base (mod+1024)
  and the per-sample row stride (3072) are INDEPENDENT parameters. Any
  kernel indexing a slice of a wider-strided parent tensor needs both —
  and a B=2/T=1 test is the minimal shape that exposes the difference.
- **32 sequential flash launches at B·H = 32 cost ~8 ms of the 25** — the
  per-(batch,head) loop is the same pattern as #74's 12 launches; batching
  heads into grid.z is mechanical and documented.

## Efficiency sweep round 6 (2026-12-05)

Baseline re-measure: **24.516 ms** (bench.cu at B=4, T=1024). The
transcript's documented next step — fusing the 32 serialized per-(batch,
head) flash launches into one grid.z = (B*H) launch — implemented:
`dit_attn_kernel_bh` derives (b, head) from blockIdx.z. Re-bench:
**22.940 ms (-6.4%, 1.50 TFLOPS)**. The 8 per-call workspace cudaMallocs
measure <1% of total (NEGLIGIBLE at 24.5 ms per the round-6 protocol);
left as-is. CUDA harness bar PASS.
