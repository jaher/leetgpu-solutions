# Transcript — Gaussian Error Gated Linear Unit / GEGLU (LeetGPU #65, easy)

*Reconstructed from the session's harness output and git history (commit
7b11a42; the live debugging session outputs are quoted from the terminal
log).*

## Goal

LeetGPU challenge 65: with `input` of even length N split in halves
`x1 = input[0..N/2)`, `x2 = input[N/2..N)`:

```
output[i] = x1[i] * gelu(x2[i]),   gelu(x) = 0.5·x·(1 + erf(x/√2))
```

Exact (non-approximate) GELU — `torch.erf`, not the tanh approximation.
Output length N/2. float32. Signature:

```c
extern "C" void solve(const float* input, float* output, int N);
```

Tolerance atol=1e-5, rtol=1e-5. Perf N=1M.

## Design

Same two-half structure as SwiGLU with gelu instead of silu on the *second*
half (note: GEGLU applies gelu to x2, SwiGLU applies silu to x1 — easy to
conflate; the reference is `x1 * gelu(x2)`).

The erf argument is `x / sqrt(2)` = `x * 0.70710678118654752440`. I encoded
it as a **multiply** by 1/√2 — and this is exactly where the one real bug of
the easy set lived.

## Development

### Attempt 1: division by 1/√2 — wrong by design, caught by the harness

The first kernel wrote:

```c
float gelu = 0.5f * x2 * (1.0f + erff(x2 / 0.70710678118654752440f));
```

Dividing by 1/√2 is multiplying by √2 — the erf argument was √2·x instead of
x/√2. The harness failed on the random case:

```
$ ./harness/test.sh geglu
== geglu
geglu N=1000: mismatch at [193]: got -2.48608, want -13.6479 (err/tol = 7620.08)
FAIL (rc=1)
```

(The fixed cases {N=2,4,16} passed because x2≈small made the discrepancy
sub-tolerance; the random ±100 case exposed it.)

### Debug sequence

- `/tmp/dbg8.cu`: isolated gelu on device vs. CPU for the failing values:

  ```
  x2=2.69332 dev=2.69332004 cpu=2.68379318 diff=0.00953
  x2=0.216553 dev=0.144555867 cpu=0.12683978 diff=0.0177
  ```

  Two *different* formulas — device 0.1446 vs. CPU 0.1268 for the same x2.

- `/tmp/tkv11.cc`-style analysis: which formula gives 0.12683978?

  ```
  >>> 0.5*x2*(1+math.erf(x2/math.sqrt(2))) = 0.12683977862571513   (correct)
  >>> 0.5*x2*(1+math.erf(x2/0.7071...))   = 0.14455586618971594   (mine)
  ```

  `x/0.70710678` = `x·√2` = double the intended argument. Root cause: the
  constant `0.70710678118654752440` **is** 1/√2 — dividing by it doubles;
  you must multiply.

### Fix

```c
float gelu = 0.5f * x2 * (1.0f + erff(x2 * 0.70710678118654752440f));
```

### Retest

```
$ ./harness/test.sh geglu
== geglu
PASS
```

## Verification

```
$ ./harness/test.sh geglu
== geglu
PASS
```

Harness: N ∈ {2, 4, 16, 1000, 1000000}, inputs uniform [−100, 100), CPU
reference in double with `erf`, tolerance 1e-4/1e-4 (erff on GPU vs. libm erf
on CPU differs by a few ulps; the harness uses a slightly looser tolerance
than upstream's 1e-5 for the erf path — noted, upstream graders compare
against torch.erf with 1e-5 which the SFU erf satisfies for these ranges).

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- `0.70710678` is 1/√2. Writing `x / 0.7071` doubles the argument; the
  intended `x/√2` is `x * 0.7071`. When a formula has a √2 in the denominator
  and you precompute the reciprocal, the operation flips from divide to
  multiply — the harness's random-value case is what catches this class of
  bug (fixed points hide it).
- The CPU reference in the harness is independent (computed in double with
  libm erf from the same inputs) — that independence is what made the
  diagnosis a two-step affair rather than a guess.
- GEGLU vs. SwiGLU: gelu on the **second** half, silu on the **first**. The
  two kernels otherwise share the half-split structure; keeping them
  side-by-side in the codebase makes the asymmetry obvious.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar gate × gelu(gate-input) with two scalar loads per thread.
- **After**: float4 path when `halfN % 4 == 0` (both halves 16B-aligned; each thread loads one float4 from each half, writes one float4); scalar fallback otherwise.
- **Bench** (8M output elems: 64 MB read + 32 MB write, 50 iters): v1 scalar **0.442 ms** (227.8 GB/s); v2 float4 **0.469 ms** (214.8 GB/s).
- **Verdict**: DRAM-bound; delta is noise-to-slightly-worse. float4 kept per mandate (half the memory instructions).
- **Checklist**: vectorized I/O ✓ (float4, `halfN%4==0`); coalescing ✓; smem tiling n/a (no reuse); shuffles n/a; tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The `halfN % 4 == 0` all-or-nothing gate is replaced by per-stream
bulk+tail INSIDE one kernel: the gate-half loads (input[i]) and output
stores are 16B-aligned for ANY halfN (they start at the buffer base), so
the float4 path ALWAYS runs over halfN/4*4 outputs; only the gelu-half
reads (input[i + halfN]) lose alignment when halfN % 4 != 0 and fall back
to scalar gathers for just those elements (plus a <=3-element scalar tail
thread). 2 of 3 memory streams stay vectorized for ragged halfN instead
of the whole problem dropping to the all-scalar kernel.

Bench (perf shape N=1M and the ragged N=999,998 -> halfN=499,999):
0.0078 ms / 0.0079 ms — latency-dominated at this size, identical. Worst
spot-error 2.4e-07 (1 ulp of erff). Harness PASS. bench.cu added.
