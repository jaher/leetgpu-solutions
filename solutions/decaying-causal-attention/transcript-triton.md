# Transcript — decaying-causal-attention (Triton, GB10 / sm_121)

**Problem (#92, medium):** output = (Q K^T/√D ⊙ mask) V with
mask[n,m] = gamma^(n−m) for m ≤ n else 0 — NO softmax (RetNet
parallel form). fp32, tol 1e-3. Perf N=4096 D=64 γ=0.9.

## Design

The #53 causal flash skeleton minus the softmax state: no m_i/l_i —
just a plain weighted accumulate. Per (BM, BD) output tile, stream
key tiles up to the block's causal bound `hi = min((pm+1)*BM, N)`;
per tile:

- scores `Q Kᵀ * scale` (fp32 ieee dot),
- decay weight `gamma^(rm − rn)` as `exp(age * log(gamma))` with
  age in fp64 — `pow`-free, exact enough at N ≤ 8192 (age ≤ 8191,
  log(γ) ≤ 0, so the exponent is ≤ 0 and never overflows),
- KEEP-form combined mask `keep = (rn <= rm) & (rn < N)` — the #104
  lesson: the drop form leaves out-of-window lanes holding exp
  garbage; here the where multiplies by 0 AFTER the decay exp, so
  masked lanes contribute nothing,
- `acc += dot(sc * w, vv)`.

BD tile table from #26/#53; num_stages=1 at BD > 128.

## Spec harness (`harness/specs2/decaying-causal-attention.py`)

fp64 reference (full (N, N) decay matrix via pow on the difference
grid), 10 cases mirroring the CUDA spec's (N, D, γ, kind, seed)
tuples: single token, γ=1 (no decay), γ=0.1 (sharp recency), zero
Q/K, all-negative, non-pow2 30, realistic 100×64. Statement example
(γ=0.5 → rows [2,4,6,8]/[3,6,9,12]) verified.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh decaying-causal-attention --skip-cuda
PASS decaying-causal-attention (triton:PASS pytorch:PASS mojo:PASS )
```
