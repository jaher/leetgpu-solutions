# matrix-multiplication — Modular Mojo transcript

## Goal

LeetGPU #2 (easy), phase 2, Mojo path: `C(M,K) = A(M,N) @ B(N,K)` fp32 on
the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API, compiled with
`mojo` from the pip `modular` wheel).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), libNVPTX.so,
`DeviceContext().name()` = "NVIDIA GB10").

## Design

4×4 register tile per thread (16 fp32 accumulators, 8 loads per k step) —
the Mojo analog of the phase-1 CUDA regblock. Full tiles take the
unblocked 16-FMA-per-k path; edge tiles (partial 4×4 at M/K boundaries)
fall back to a scalar bounds-guarded per-element loop, so arbitrary
M/N/K work with one kernel. Grid: 16×16 threads/block, each block covers
64×64 outputs. Host side: LCG payloads, enqueue_create_buffer/copy/
enqueue_function with tuple `grid_dim=(gx, gy)`/`block_dim=(bx, by)`,
host verify per case.

## Development

A chain of Mojo 1.2 language discoveries, each parse-gated:

1. **`comptime` tuple lists aren't runtime-iterable**: `for si in
   range(len(cases))` over a `comptime cases = [...]` fails ("cannot
   materialize ... not ImplicitlyCopyable"); `comptime(...)` inside
   `range(` is a parse error; `@parameter for` is gone. The working form
   is **`comptime for si in range(len(cases)):`** — a compile-time
   unrolled loop — with `comptime m = cases[si][0]` element extraction.
2. **`ref` is a reserved word** in Mojo 1.2 (like `out`): `var ref = 5`
   fails with `unexpected token in expression` at the colon-less
   declaration — the error points at `var`, not the name, so this took a
   bisect (Int/UInt64 annotations parse fine; only the name was broken).
   Renamed to `want`.
3. **Typed float annotations need explicit constructors**:
   `var acc: Float32 = 0.0` is rejected (a float literal won't
   materialize into Float32 in annotation position) — `var acc: Float32
   = Float32(0.0)` parses. Int literals (`var x: Float32 = 3`) coerce
   fine.
4. **2D grid dims are plain tuples**: `IndexList[2](...)` is not in scope
   (needs std.utils import) and `Dim(...)` doesn't exist; the
   `enqueue_function` signature takes `Dim` which a tuple literal
   `(gx, gy)` satisfies. Verified the axis order empirically
   (grid_dim=(4,2): block_idx.x sweeps 0..3, block_idx.y over 0..1 —
   CUDA convention, first tuple element = x).
5. **Numerics of the self-check**: the 4-accumulator kernel vs the
   sequential host sum differs by fp32 accumulation-order noise — abs
   ~1.3e-3 at 256×192×128 (products of magnitude ~100, sums ~±2000),
   which breaks a raw absolute 1e-3 gate. Switched the gate to
   allclose-style scaled error `err / (|want| + 1)` with a 1e-2 guard;
   the final 4×4 kernel actually lands worst 0.0 (exact) on all cases.
6. Kernel evolution at 1024³: naive per-element 1.19 ms (1.80 TFLOPS) →
   2×2 register tile 0.63 ms (3.41 TFLOPS) → 4×4 tile **0.48 ms
   (4.48 TFLOPS)**. 8×8 (64 accumulators) skipped — register spill
   territory (the phase-1 CUDA regblock's smem staging isn't available
   in this pointer-kernel driver path).

## Verification

`python3 harness/test_phase2.py mojo matrix-multiplication` →
```
case  0  m= 2  n= 2  k= 2  ok (worst  0.0 )
case  1  m= 1  n= 3  k= 1  ok (worst  0.0 )
case  2  m= 2  n= 3  k= 1  ok (worst  0.0 )
case  3  m= 5  n= 3  k= 1  ok (worst  0.0 )
case  4  m= 8  n= 6  k= 10  ok (worst  0.0 )
case  5  m= 32  n= 8  k= 16  ok (worst  0.0 )
case  6  m= 256  n= 192  k= 128  ok (worst  0.0 )
matrix-multiplication mojo: all ok
== matrix-multiplication: mojo PASS
```

## Benchmarks (GB10, sm_121; 1024³ fp32, 100-run mean, host clock)

| variant | time | throughput |
|---|---|---|
| 4×4 register tile (final) | 0.480 ms | 4.48 TFLOPS |
| 2×2 register tile | 0.629 ms | 3.41 TFLOPS |
| naive per-element | 1.194 ms | 1.80 TFLOPS |
| CUDA regblock + smem (phase-1) | — | 6.32 TFLOPS (2048³) |

The 4×4 tile closes ~71% of the gap from naive to the CUDA smem-staged
regblock; the remaining gap is the missing shared-memory reuse (each
thread re-loads its A rows and B columns from L2/L1).

## Teaching pass

- `comptime for` is Mojo 1.2's replacement for both `@parameter for` and
  runtime iteration over comptime containers — the unrolled loop is the
  only way to walk a comptime list and materialize its elements.
- Reserved words now include `ref` (alongside `out` from the gate) — the
  parse error lands on `var`, never on the word itself; when an innocent
  declaration "can't parse", rename the variable first.
- Float-typed `var` annotations reject bare literals but accept
  constructor calls — write `var x: Float32 = Float32(0.0)`.
- `grid_dim`/`block_dim` take tuple literals with CUDA axis order (x
  first); no IndexList import needed.
- Register tiling transfers to Mojo unchanged: 4×4 accumulators buy
  2.5× over naive exactly like the CUDA ladder predicts (M09).
