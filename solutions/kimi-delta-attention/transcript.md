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
