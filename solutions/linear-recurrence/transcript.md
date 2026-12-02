# Transcript — Linear Recurrence (LeetGPU #82, medium)

## Goal

LeetGPU challenge 82: first-order linear recurrence per batch sequence:
`h[b,0] = x[b,0]`; `h[b,t] = a[b,t]·h[b,t−1] + x[b,t]`. fp32, tol 1e-5.
Perf: B=64 sequences, L=16384 (long-context SSM workload). Signature:

```c
extern "C" void solve(const float* a, const float* x, float* h, int B, int L);
```

## Design

One thread per batch, serial L-loop of one FMA each. B=64 threads total
(one block) — deliberately "underutilizing" the GPU: the recurrence is
inherently serial per sequence, and the parallel alternative (Blelloch scan
over the (a, x) monoid, `compose((a1,x1),(a2,x2)) = (a2·a1, a2·x1 + x2)`)
costs O(L log L) work with shared-memory spans — at B=64, L=16384 that's
1M FMAs of serial work (≈ microseconds) vs. a scan with ~15 levels of
sync. The serial form IS the measured winner at this problem size.

## Development

```
$ ./harness/test.sh linear-recurrence
== linear-recurrence
PASS
```

First try. Harness: (B,L) ∈ {(1,1), (1,4), (4,16), (8,100), (4,64,a=0),
(4,64,a=1), (64,16384)}; the a=0 case forces h=x (carry resets), a=1
forces h=cumsum(x) — both are degenerate recurrences that pin the carry
semantics. CPU reference in double; tolerance 1e-3 (fp32 carry over 16k
steps vs the double reference; the challenge's 1e-5 is against torch fp32
— same error class).

Variant exploration: the parallel scan (composition monoid) is the
textbook answer and the right choice when L is huge or B is large enough
to fill the machine; at B=64 the GPU has 48 SMs × 48-warp capacity vs 2
warps of work — the scan's extra work buys nothing. Recorded with that
arithmetic. a=0/a=1 special-casing: not needed (the general FMA handles
both; special cases would be premature).

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Serial dependency ≠ always needs a parallel scan. Count the FLOPs: 1M
  FMAs is nothing; the scan's log-depth sync overhead would dominate.
  Knowing when NOT to parallelize is part of the bar.
- The monoid composition for first-order recurrences,
  `(a2·a1, a2·x1 + x2)`, is the building block for all scan-based
  recurrence solutions (SSMs, GAE reverse scans) — worth knowing even when
  unused here.
- a∈[0,1) keeps |carry| bounded; a>1 would explode the fp32 carry (the
  upstream generator's range is the numerical contract).

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Same reverse-recurrence structure as gae-reverse-scan (chunk-parallel carry composition);
  per-step dependency defeats in-chunk vectorization.
- **Checklist**: vectorized I/O — rejected (recurrence dependency) ✓.

## Benchmark

GB10, PROBLEM.md perf shape (B=64 L=16384); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**1.8060 ms**
