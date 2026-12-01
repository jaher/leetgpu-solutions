# Fused AdamW — transcript

## Goal
One fused in-place AdamW step over params/grad/m/v (N up to 16,777,216; perf shape
16.7M, t=1000). Decoupled weight decay on the pre-update params, moment updates,
bias-corrected adaptive step — in that order.

## Design (shipped)
Single streaming kernel, float4 when N%4==0 (16.7M % 4 = 0), scalar twin otherwise.
Bias corrections `1-beta^t` are computed once on the host (`powf`) and passed as
scalars, so the kernel body is 3 loads + 3 stores per element with no redundant work:

    p *= (1 - lr*wd)                       // decoupled decay, pre-update value
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g*g
    p -= lr * (m/bc1) / (sqrtf(v/bc2) + eps)

## Development (failures and fixes)
- Spec-side only: the first spec draft reused the int-tensor helper types
  (`(int*)cuda_malloc_f`) for float buffers — compile-time caught, fixed to
  `cuda_malloc_f`. The solution itself passed all cases on the first run.

## Verification
- `./harness/test.sh fused-adamw` → **PASS**: both statement examples (hand-checked,
  including the decoupled-decay order), warm moments at t=1000, N=7 (scalar path),
  beta=0/lr=1/wd=1 extremes, perf shape N=16.7M — double-precision reference,
  tolerance 1e-5.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral streaming elementwise).

## Benchmarks (GB10, 2026-11-29, N=16,777,216, best of 5)
- **2.06 ms** — 448 MB (3 reads + 3 stores... precisely: params/grad/m/v reads +
  params/m/v writes = 7 × 64 MB = 448 MB) at **217 GB/s**, ~94% of the ~231 GB/s DRAM
  streaming peak. Nothing left on the table for an elementwise kernel.
- **Checklist**: coalescing ✓; vectorized I/O ✓ (float4 main path, scalar fallback for
  N%4≠0); smem/shuffles/tensor cores — NA (zero reuse, pure streaming); the only
  remaining trick (more elements per thread) is a no-op at DRAM peak.

## Teaching pass
- A fused optimizer step is the canonical "bandwidth is the program" kernel: 7 tensor
  streams, zero reuse, 217 GB/s. The fusion win is real (7 kernels → 1 saves 6
  round-trips of the parameter set) but once fused, the kernel is memory-bound by
  construction — the only remaining lever is load width, and float4 saturates it.
- Compute hoisting matters even in trivial kernels: host-side `powf` for the bias
  corrections (instead of a per-thread `powf(beta, t)`) removes a transcendental from
  the inner loop. With 16.7M threads that is 16.7M avoided powfs — small against 448
  MB of traffic, but free.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The `if (N % 4 == 0)` all-or-nothing gate is removed: the float4 kernel
ALWAYS updates N/4*4 elements (3 loads + 3 stores per element, DRAM-bound);
when N % 4 != 0 a 1-launch 4-thread tail kernel updates the remaining <4
elements. A ragged N no longer downgrades the whole optimizer step to
scalar.

Bench (perf shape N=16,777,216 — 448 MB traffic): 2.128 ms (211 GB/s),
unchanged from the pre-sweep round (DRAM-bound; the tail launch is noise,
and the perf shape never takes it). Harness PASS on all cases including
the N=7 scalar-path case, which now exercises the fused bulk + 3-element
tail instead. bench.cu unchanged.
