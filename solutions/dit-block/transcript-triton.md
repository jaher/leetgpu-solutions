# Diffusion Transformer Block — Triton (LeetGPU #116, hard)

Target: `python3 harness/test_phase2.py triton dit-block`
Result: **PASS, all 3 cases** (fp64 torch-verified spec,
`harness/specs2/dit-block.py`).

## Design

Kernel pipeline per batch sample (fp64 accumulation, fp32 I/O):

- `_modrow_kernel[(B, 3072)]` — modulation rows: SiLU(c)·W_ada[o] +
  b_ada[o] (thread per output element of the adaLN layer).
- `_ln_kernel[(B·T,)]` — fp64 mean/var over 1024-wide masked 512
  cols; h = LN(x)·(1+alpha) + gamma (alpha/gamma read per-row from
  the mod buffer at the slice offsets).
- `_qkv_kernel` — thread per (bt, n-tile): h@W^T + b (reused for
  W_fc1 with different offsets).
- `_attn_kernel[(B·8·T,)]` — thread per (b, head, q-row): the #53
  three-pass softmax over full T (bidirectional), head slices of the
  packed qkv at h·64 / 512+h·64 / 1024+h·64, scale 0.125.
- `_projadd_kernel` — attn@W_o^T + b_o; x1 = x + g_msa·proj fused.
- `_geluadd_kernel` — GELU_tanh(f)@W_fc2^T + b_fc2;
  out = x1 + g_mlp·mlp fused.

## Bugs found and fixed

- **Packed-buffer offsets (the big one)**: every kernel loading from
  the flat `weights` buffer initially indexed WITHOUT its matrix
  offset — W_qkv rows read W_ada's memory, b_ada read W_ada row 0.
  The stage-by-stage diagnosis (mod ok, h ok, qkv off by 3.7)
  isolated each stage; fix: pass w_off/b_off to every GEMV kernel
  (1575936/2362368 for qkv, 2626048 for b_o, 3677184/4725760 for the
  fc2 path — note W_fc2 is (512, 2048) so its row stride is 2048).
- `tl.math.tanh` doesn't exist in triton 3.8.0 — tanh via the
  sigmoid identity `2/(1+exp(-2x))`.
- The mod kernel initially loaded `b_ptr + o` without the b_ada
  offset (1572864) — same class of bug, caught first by hand-computing
  row 1.

## Notes

- GELU tanh approximation per the statement (not exact erf).
- Modulation scale is (1 + alpha), not alpha.
- Attention is bidirectional — no causal mask.
