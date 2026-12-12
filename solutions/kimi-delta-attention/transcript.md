# Transcript — Kimi Delta Attention (LeetGPU #120, medium)

## Goal

Linear attention with a (d, d) associative-memory state per batch and a
delta-rule update, per step t:

```
S[i][j] *= a_t[i]                                (channel-wise decay)
kS[j]   = Σ_i k_t[i] · S[i][j]
S[i][j] += b_t · k_t[i] · (v_t[j] − kS[j])       (delta rule)
o_t[j]  = Σ_i q_t[i] · S[i][j]
```

Q/K/V/alpha (B,T,d), beta (B,T). tol 1e-3. Perf shape: B=4, T=8192,
d=128 — 32768 serial steps of d² = 16K-element state updates.

## Design

Block per batch (the recurrence over t is serial; the parallel axes are
batch and d):

- S staged in shared memory with PADDED rows (d+1 floats) so the
  column walks (`kS[j] = Σ_i k[i]·S[i][j]`, `o[j] = Σ_i q[i]·S[i][j]`)
  don't bank-conflict (stride d floats hits one bank without padding).
- Per step: stage k/v/q/a vectors → decay rows (one thread per row) →
  column-walk kS (one thread per column) → flat d² delta update →
  column-walk output. 512 threads so the d-wide phases and the flat
  phase overlap.
- 64KB dynamic smem (128×129×4B) + vectors.

## Development

1. **FAIL 1 (harness reference precision)**: the first harness run
   failed (2,64,32) at 2.0× tolerance — my CPU reference accumulated S
   in DOUBLE while the kernel (and the actual platform reference, which
   is torch float32 state) uses float. The double reference was
   stricter than the platform's comparison; switching the harness
   reference to float accumulation (matching torch) is the honest fix,
   not loosening the kernel. PASS after the reference fix.

2. Benchmark (GB10, B=4 T=8192 d=128):

```
v1 256thr     92.86 ms
v2 128thr    146.46 ms
v2b 512thr (shipped)  66.28 ms
```

- 512 threads wins by 29% — the d=128 column walks leave half the block
  idle at 256; the extra threads cover the flat d² update phase.
- The kernel is smem-throughput bound on 4 blocks (one per batch): each
  step does ~4d² smem touches; 8192 steps × 4 batches.
- Chunked scan over t (composing per-step rank-1-modified maps) was
  considered and rejected: composing two d×d linear maps costs d³ —
  more than the d² per-step update it would replace.
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Verification

```
$ ./harness/test.sh kimi-delta-attention
== kimi-delta-attention
PASS
$ ./harness/multiarch.sh kimi-delta-attention
== kimi-delta-attention: sm_90 OK
== sm_100 OK
```

Harness cases: upstream list — (1,1,1), (1,2,2), zero-k/v, alpha=1,
(2,16,8), (2,64,32), non-pow2 (1,30,7) and (3,100,24), (2,200,64),
(2,1024,128), and the perf shape (4,8192,128).

## Teaching pass

- **Delta-rule linear attention**: the state is a key→value associative
  memory; each step erases the component of S along k_t (via
  (I − b·k k^T)) and writes b·k·v^T — hence "delta". The channel decay
  α keeps old memories fading.
- **Serial recurrences want threads across the state, not across time**:
  with only B=4 batches, the whole GPU runs 4 blocks; inside each, d
  threads walk state rows/columns and the d² update flattens across all
  threads. Padding smem rows to d+1 converts the column walks from
  16-way bank conflicts to conflict-free.
- **Reference precision must match the platform, not exceed it**: a
  double-precision CPU reference of a float32 torch computation fails
  legitimate float kernels at long accumulation chains (8192 steps
  here). The harness reference should reproduce the platform's
  arithmetic — float state, float accumulation — so tolerances mean
  what the platform's mean.

## M02 sweep (2026-12-02)

float4 staging of the per-step k/v/q/alpha vectors (d%4==0 gate; smem stores
via aligned float4, update loops unchanged): bench measures 66.20 ms vs the
recorded 66.28 ms — flat (the kernel is serial-recurrence-bound, not
staging-bound). KEPT: identical results, no regression, M02 covered.

## Round-22 p04 chunked-scan / split-walk adjudication (2026-12-12, NO-GO with numbers)

Round 22 family B targeted this problem as a chunked tensor-core scan
("serial state recurrence, 0.1% of roof"). Both candidate directions were
built, measured, and rejected. The shipped serial kernel stands.

### What was measured first

| quantity | value |
|---|---|
| baseline (shipped, 512-thr) | **64.07 ms** at B=4 T=8192 d=128 |
| blocks launched | **4** on a 48-SM part = **8.3% utilization** |
| FMA-issue floor | ~0.70 ms (128 FMA/thread/step ideal) |
| measured per step | ~11,700 cycles |
| **off the FMA floor** | **91.7x** |

So the kernel is bound by the dependent smem-load chains and the five
`__syncthreads()` per step, not by arithmetic. That is what both candidates
attacked.

### Candidate 1 — decay folded into k (algebraically exact, numerically fatal)

The decay scales row `i` by `a[i]`, and the next phase computes
`kS[j] = sum_i k[i] * S_decayed[i][j]`. Substituting gives
`kS[j] = sum_i (k[i]*a[i]) * S_old[i][j]`, so the kS phase can read the
UNDECAYED state with a pre-scaled `k`, and the decay fuses into the
elementwise update pass — removing one pass and one barrier from the critical
path.

Verified **exact in fp64 (2e-13)** against the shipped recurrence, and exact
on the problem statement's own worked example. It still **fails the harness**:

| shape | shipped | folded |
|---|---|---|
| B=2 T=200 d=64 | PASS | worst err/tol 1.309, 3250/25600 bad |
| B=2 T=1024 d=128 | PASS | worst err/tol 4.088, 230175/262144 bad |

### Candidate 2 — split the serial column walks (same fate)

The kS and output phases each run one thread per column walking `d` rows
serially; with d=128 and 512 threads that leaves 384 threads idle at the
barrier while 128 execute `d` DEPENDENT smem loads. Splitting each column's
walk over `LPC` adjacent lanes and combining with a shuffle tree shortens that
chain. Operation order was otherwise left untouched.

Divergence from the shipped kernel grows smoothly with `d`:

| d | worst abs diff vs shipped |
|---|---|
| 2 | 2.98e-08 |
| 8 | 2.86e-06 |
| 32 | 1.91e-05 |
| 64 | 5.80e-04 |

A smooth growth with `d` is the signature of **fp32 accumulation-order drift**,
not a logic bug: the shipped form sums `i = 0..d-1` serially, the split sums
strided partials and then a tree.

### Why both fail: the recurrence is chaotic

The state update is a product of `d x d` matrices over `T` steps, and it
amplifies O(ulp) differences to O(1). Two independent measurements:

- An fp64 CPU reference of this recurrence reaches **1.1e+47** (and inf) on
  some seeds — the *reference itself* overflows, so the 1e-3 bar is only
  meaningful because the platform's own arithmetic happens to stay bounded.
- A pure-numpy fp32 experiment with **bit-identical math** but a 2-way split
  of the `kS` sum at d=32/T=128 differs from the serial order by
  **4.19e+12** absolute. At d=64/T=512 the split order overflows to **NaN**
  where the serial order stays finite.

**Conclusion:** the shipped serial summation order IS the reference order, and
it is the only association that stays inside the 1e-3 bar at long T. Any
restructuring that changes association — folding the decay, splitting a walk,
reassociating a reduction — is a numerical no-go here regardless of how exact
it is algebraically. This sharpens the repo's existing lesson ("reference
precision must match the platform, not exceed it") to include matching the
platform's **association**, not just its dtype.

### The chunked-scan idea, adjudicated on its own terms

The chunked form is algebraically sound and was verified to **2e-17**:

```
S_t = G_t S_{t-1} + H_t,  G_t = Diag(a_t) - b_t k_t (a_t k_t)^T,  H_t = b_t k_t v_t^T
S_end = M_c S_start + N_c,  M_c = G_{C-1}...G_0
```

`M_c` and `N_c` depend only on `(k, a, v, beta)` — never on `S_start` — so
phase 1 parallelizes to `B*T/C` blocks (64-512 at the perf shape) instead of
the shipped 4. The rank-1 structure of `G_t` is what makes it cheap:

```
G@M = Diag(a)@M  -  b * k * ((a*k)^T @ M)
    = row-scale (d^2)  -  outer( matvec (d^2) )
```

so phase 1 costs `2*d^2` per step, **not** `d^3` — 1.07 GFLOP total, against a
64 ms baseline. On paper the ceiling is very high.

It is still a NO-GO, for the reason above: phase 1 must reproduce the shipped
association bit-for-bit to stay inside the bar, and a parallel restructure
cannot — the whole point of chunking is to change how the products are formed.
The chaos is not an implementation detail to tune around; it is the binding
constraint on this problem.

### Probe-caught bug worth recording

The first split implementation put a per-lane `break` (for `col >= d`) *before*
a full-mask `__shfl_down_sync`. Lanes that broke exited while their quad
partners entered the shuffle — a divergent full-mask shuffle that **deadlocks
sm_121**. It hung on the smallest possible case (B=1 T=2 d=2) with zero output,
which is how it was identified. Fix: make the column bound block-uniform and
let out-of-range columns contribute 0 instead of breaking. This is the same
class the round-22 differential-attention verdict recorded; it recurs whenever
a shuffle sits behind a data-dependent exit.
