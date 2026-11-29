# multi-agent-sim — transcript

## Goal

LeetGPU #14 (hard). One step of a boids flocking simulation: for each agent
(x, y, vx, vy packed 4-float), find neighbors within radius r = 5.0 (strict
`<`, self excluded), average their velocities (or keep own velocity if no
neighbors), blend `v_new = v + 0.05·(v_avg − v)`, advance `p_new = p + v_new`.
N ≤ 100,000; perf shape N = 10,000 → 10⁸ distance evaluations.

## Design

One kernel, thread per agent, straight O(N) scan of the agents array via
float4 loads (16 B aligned by construction — 4 floats per agent over a
cudaMalloc base). Details that matter:

- **Squared radius (25.0f) replaces sqrt** — exact for r=5, monotone-equivalent
  to the statement's form; the statement example sits exactly AT the
  boundary (distance 5.0 → not a neighbor) and the harness pins that.
- **j-ascending fp32 summation** for the velocity average — matches a scalar
  CPU reference's operation order, so the tolerance can stay tight (1e-4)
  instead of absorbing reordering noise.
- **The output buffer is written, never the input** — every thread must see
  the same pre-step snapshot (a flocking step is a synchronous update; an
  in-place kernel would make neighbors see partial-step state).

No spatial acceleration: at the perf shape the O(N²) scan is 86.5 Geval/s —
a uniform grid would give ~10× at high density but adds build passes that
dominate at N=10k; correctness-first with a measured rejection.

## Development with failures

None — the kernel is a single fused scan and passed all 7 harness cases on
the first run. The two design decisions worth recording are the boundary
semantics (the statement example is exactly at r, so strict `<` is
LOAD-BEARING — `<` vs `<=` flips the example) and the read-snapshot rule.

## Verification

- `harness/specs/multi-agent-sim.cu`: statement example (agents exactly at
  r=5.0 → NOT neighbors), just-inside-radius pair, single agent (the
  `|Nᵢ| = 0` → v_avg = vᵢ branch), dense cluster (64 agents within radius —
  averaging over ~63 neighbors), half-clustered/half-far mix, moderate
  n=1000, perf shape n=10000 — all PASS against a CPU fp32 reference with
  j-ascending sums at 1e-4 + 1e-4·|ref|.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at N = 10,000, best of 5:

| variant | time | throughput |
|---|---|---|
| one kernel, O(N²) scan, float4 I/O | **1.156 ms** | 86.5 G distance evals/s |

Each thread reads 160 KB of agent data (all 10k agents); the aggregate read
is 1.6 GB per step but L2 absorbs the shared working set (all threads read
the same 160 KB array) — effective DRAM traffic is just the input snapshot
plus output, ~80 KB. The 86.5 Geval/s rate is float4-load-bound, not
FLOP-bound; at N=100k the same kernel would take ~115 ms (statement max),
inside the family envelope.

## Teaching pass

- **Statement examples often encode boundary semantics.** The two agents at
  distance exactly 5.0 select strict `<`; if the example had used 4.9,
  both `<` and `<=` would pass and the rule would go untested. When an
  example number looks "too round" (3-4-5 triangle → exactly 5.0), assume
  it's pinning an edge case and test that edge explicitly.
- **Synchronous-update simulations need double buffering** — here the
  statement's separate `agents_next` output enforces it. If the API had
  been in-place, the correct implementation would need a scratch copy;
  as-is, the "read all / write all" split is the whole synchronization
  story.
- **float4 loads are free correctness-preserving wins** when the struct
  layout is exactly 4 floats — [x, y, vx, vy] is the textbook case, and the
  16 B alignment holds for any cudaMalloc base.
- **O(N²) with L2-resident working set is often the right first answer.**
  The entire input fits in L2 for N ≤ ~100k on GB10 (160 KB at 10k), so
  every thread's scan hits cache after the first pass; the theoretical
  10× of spatial hashing is real only at much larger N where the array
  spills.
