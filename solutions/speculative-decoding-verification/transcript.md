# Transcript — Speculative Decoding Verification (LeetGPU #87, medium)

## Goal

Per batch `b`, walk the T draft tokens: accept `draft_tokens[b,i]` with
`alpha = min(1, q/p)` (`p = draft_probs[b,i,tok]`, `q = target_probs[b,i,tok]`,
test `uniform_samples[b,i] < alpha`). Accepted tokens are written at
`output_tokens[b,i]` and the walk continues. On the first rejection, sample a
replacement token from `clamp(target - draft, 0)` normalized (uniform fallback
when the sum is 0) via `searchsorted(cumsum, uniform_samples[b,T])` (left), stop
the walk. If all T tokens are accepted, sample a bonus token from
`cumsum(target_probs[b,T-1])` with the same sample. Unwritten positions stay 0
(platform pre-zeroes). Integer output → exact match required.

Upstream shapes: functional (4,8,64,s10), (8,8,256,s20), (4,6,30,s30),
(16,8,1000,s50) plus accept-all / reject-first edges; perf (64, 8, 32768, s0)
with sparse probs (K=64 active tokens per position).

## Design

One block per batch (256 threads). The accept/reject walk is inherently serial
(T ≤ 8 scalar steps with data-dependent early exit), so the design is:

- **Walk**: every thread evaluates the same `(tok, p, q, alpha, u)` per step
  (broadcast reads, no divergence in the decision). On accept, thread 0 writes
  the token and the loop continues (NOT breaks — first iteration of this file
  broke on accept, which skipped the bonus path; caught by the accept-all
  harness case).
- **Rejection path**: block-parallel work.
  1. Sum of `max(target−draft, 0)` over V, strided across threads.
  2. Block-parallel crossing search: contiguous chunks (thread t owns
     `[t·c, (t+1)·c)`, c = ceil(V/nt)) → per-chunk sums are nested prefixes of
     the global CDF → warp-shuffle inclusive scan + warp-base offsets give
     each thread's exclusive prefix → each thread walks only its own c-element
     chunk for the first `run >= r·total` crossing → `atomicMin` picks the
     globally first crossing. This replaces a single-thread serial walk over
     V=32768 (~80µs/batch) with a c-element walk per thread.
- **Uniform fallback** (total == 0): cdf = cumsum(1/V) → searchsorted-left is
  the first v with `(v+1)/V >= r`, i.e. `v = ceil(r·V − 1)` clamped to
  `[0, V−1]`. Verified against `bisect_left` over 2000 r-values × 6 vocab
  sizes (0 mismatches) before wiring in. (The naive `(int)(r·V)` I first wrote
  is wrong — it disagrees with searchsorted-left for r exactly on or just
  above a k/V boundary.)
- **Bonus path**: gated on the walk completing without rejection via a shared
  outcome flag (a plain `return` on accept exits all threads — they all
  evaluate the same u/alpha — and skips the bonus code entirely).

## Development

1. **First version, serial walk** — wrote the kernel with (a) `return` on
   accept, (b) `(int)(r*V)` uniform fallback, (c) a convoluted bonus index
   expression `target_probs[((b*(T-1)+(T-1)-(T-1))*V + (T-1)*V + v]`
   (evaluates correctly but unreadable — simplified to
   `[(b*T + T-1)*V + v]`). Built the spec harness mirroring the upstream
   generators (sparse probs K=64, accept-all, reject-first).

2. **FAIL 1 (accept-all, B=1 T=1 V=4)**: `out[b=0,pos=1]: got 0 want 1`.
   The `return` on accept makes ALL threads exit (they all evaluate the same
   u/alpha), so nobody falls through to the bonus-token code. → shared
   `s_outcome` flag + `break` instead of `return`.

3. **FAIL 2 (reject-first, B=1 T=2 V=8)**: `out[b=0,pos=2]: got 7 want 0`.
   The bonus block ran unconditionally after the loop — a rejected batch was
   also getting a bonus token at position T. → gate the bonus on
   `s_outcome == 0`.

4. **FAIL 3 (accept-all again)**: `out[b=0,pos=1]: got 0 want 1` — same
   symptom as FAIL 1 but a different cause: `continue` on accept was actually
   `break` in the first fix. The reference CONTINUES the walk on accept
   (accepts positions 0..T-1, bonus at T); only rejection terminates. Fixed:
   accept → `continue`, rejection → break with outcome 2.

5. **PASS** (serial-walk design) — all 11 harness cases, then multi-arch
   sm_90/sm_100 compile checks OK.

6. **Perf round 1 (random-prob bench)**: v1 serial 4.21 ms, 128-thread
   4.22 ms, float4 sum 3.94 ms — but this bench used DENSE random probs,
   where every batch rejects immediately and the serial walk always fires.
   Not the upstream shape.

7. **Perf round 2 (upstream sparse shape, B=64 T=8 V=32768)**: serial walk
   5.26 ms/call — the thread-0 CDF walk over 32768 floats dominates.

8. **v4 parallel crossing, first attempt — WRONG**: strided per-thread chunks
   (thread t walks t, t+nt, t+2nt, …) with a warp-prefix start offset.
   Output diffs vs serial: 64/576 (exactly one per batch = every rejection).
   Root cause found by CPU simulation (`/tmp/sim_v4.py`, 1882/2000 trials
   disagree): a strided chunk's running sum is NOT a nested prefix of the
   global CDF — thread t's run at position t+k·nt only contains its own
   chunk's elements plus the prefix before its chunk START, missing other
   threads' elements between them. The crossing test `run >= r·total` fires
   far too early (e.g. ref 821 vs v4 187).

9. **v4 fixed: contiguous chunks** (thread t owns `[t·c, (t+1)·c)`). CPU
   simulation of the fixed algorithm: 0/2000 disagreements. Wired in →
   harness PASS (all 11 cases), multi-arch OK.

## Verification

```
$ ./harness/test.sh speculative-decoding-verification
== speculative-decoding-verification
PASS
$ ./harness/multiarch.sh speculative-decoding-verification
== speculative-decoding-verification: sm_90 OK
== speculative-decoding-verification: sm_100 OK
```

Harness cases (mirroring upstream generators): reject-first (1,1,4), (1,2,8),
(4,4,16); accept-all (1,1,4), (2,4,8), (8,8,128); mixed sparse (4,8,64,s10),
(8,8,256,s20), (4,6,30,s30), (16,8,1000,s50) + the upstream docstring example
(B=1, T=3, V=4, expected [1,3,0,0]).

## Benchmark (GB10, sm_121, upstream perf shape B=64 T=8 V=32768, sparse probs)

```
$ ./harness/perf.sh speculative-decoding-verification
v1 serial walk (256 thr, scalar sum)       5.4881 ms/call
v2 serial walk (128 thr, scalar sum)       5.6335 ms/call
v3 serial walk (256 thr, float4 sum)       5.3979 ms/call
v4 parallel crossing (256 thr)             0.1066 ms/call   <- winner
v5 parallel crossing (512 thr)             0.1171 ms/call
```

- v4 beats the serial walk by **51×** (0.107 vs 5.49 ms): the serial walk is
  32768 sequential single-thread loads per rejection; v4 reduces that to
  128 sequential per thread across 256 parallel threads plus a scan.
- 512 threads/block is slightly worse (fewer resident blocks, same work).
- float4 helps the sum pass (~7% on the serial design) but is irrelevant
  once the crossing search dominates — not kept (the contiguous walk reads
  the same rows twice; the sum pass is no longer the bottleneck).
- Random-prob (dense) intermediate bench for reference: serial 4.03–4.21 ms,
  float4 3.84–3.94 ms — the serial design's cost is walk-dominated either way.

Shipped: v4 design (contiguous-chunk parallel crossing search), 256 threads.

## Teaching pass

- **Speculative decoding verification** is the accept/reject sampling loop at
  the heart of speculative decoding: cheap draft model proposes T tokens, the
  expensive target model's distribution either accepts each (prob min(1,q/p))
  or resamples from the residual `clamp(q−p, 0)` — which is guaranteed to sum
  to a proper distribution remainder, making the output distribution exactly
  the target's (mathematically lossless). The bonus token keeps the output
  length fixed at T+1.
- **`for`-else semantics**: the reference's Python `for…else` runs the bonus
  only when the loop was never broken. Translating that literally to CUDA
  needs a shared outcome flag, because `break`/`return` on a condition every
  thread evaluates identically exits the whole block uniformly — you cannot
  "fall through" selectively.
- **searchsorted-left** = "count of entries strictly less than the query".
  On a CDF it returns the first index with `cdf[idx] >= r`. Beware hand-
  rolled `(int)(r·V)` shortcuts for uniform distributions: they disagree at
  boundary values. `ceil(r·V − 1)` is the exact closed form for cumsum(1/V).
- **Parallel prefix-dependent search**: to find the first index where a
  running sum crosses a threshold, chunk the data CONTIGUOUSLY so chunk sums
  are nested prefixes, scan the chunk sums, then search each chunk in
  parallel and reduce with atomicMin. With STRIDED chunks the per-thread
  running sums are not nested prefixes — the search silently returns wrong
  (too-early) crossings. This bit me here and is the single most reusable
  lesson of this problem.
- **Order-independence as a spec property**: upstream generates sparse probs
  (≤128 nonzero terms in `adjusted`) specifically so CDF summation order
  cannot change results — that license is what makes a parallel reduction +
  `r·total` threshold comparison (instead of the reference's sequential
  `acc/total >= r`) safe.
