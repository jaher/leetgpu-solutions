# 2D FFT — Triton transcript (LeetGPU #78)

**Spec**: 2D DFT via row-column decomposition, interleaved re/im
row-major; fp64 reference; tol = 5e-3·(1+max(M,N)/256)·(1+0.05·|ref|).
Perf M=N=2048.

## Structure

Row-column decomposition with an iterative radix-2 Cooley-Tukey per
1-D sequence:

1. `_bitrev_kernel` — stage 0: bit-reversal permutation through a
   global scratch (computed via bit-shift accumulation on the lane
   index).
2. `_fft_pass_kernel` — one butterfly stage per launch: XOR-partner
   pairing (`partner = lanes ^ half`), twiddle `W_len^j` via fp32
   cos/sin, and the standard `E ± W·O` with the operand roles assigned
   by `upper = (lanes & half) == 0` (the even element reads its own
   value as `a` and the partner as the odd operand `b`; the odd element
   swaps roles and conjugates the sign).
3. Rows run as m sequential 1-D FFTs on row slices; the column pass
   gathers strided columns and runs the same 1-D FFT; results written
   back interleaved.

## Bugs hit (fixed in-session)

1. **Butterfly operand roles**: the first version computed
   `out_lower = re[lower] − W·re[upper]` — the lower element must use
   the UPPER (even) value as `a` and subtract `W` times ITSELF:
   `a = own if upper else partner`. The 2×2 impulse case showed exactly
   the signature ([1,0,−1,0,−1,0,1,0] vs all-ones).
2. Dead drafting stubs from the first register-resident attempt removed
   — that design (2048-wide register arrays + intra-block shuffle) is
   not expressible in this Triton; the global-scratch round-trip
   version is the honest working structure.

Perf note (honest): O(N log N) global-memory passes per row — several
times slower than cuFFT (the PyTorch variant); correctness is the
phase-2 bar here.

## Result

```
== 2d-fft: triton PASS                 (all 5 spec cases)
PASS 2d-fft (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-fft`.
