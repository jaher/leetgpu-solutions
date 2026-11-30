# Kimi Delta Attention — Mojo (LeetGPU #120, medium)

Target: `python3 harness/test_phase2.py mojo kimi-delta-attention`
(= `mojo solutions/kimi-delta-attention/kimi_delta_attention.mojo`,
self-checked against an fp64 host reference over the same inputs).
Result: **PASS, 6/6 self-check cases** (statement example, 1/1/8,
2/16/1, 2/32/16, 1/8/8, 1/12/8 zero-K).

## Kernel layout

`kda_kernel2` — one thread per batch (grid B, block 1): the
sequential recurrence over t with a scalar fp64 walk of the (d, d)
state. The state lives in a DEVICE BUFFER (one (d, d) slab per batch,
pre-zeroed by the host via a copied zero buffer — device buffers are
uninitialized). Per step: row decay (alpha), k^T S fold over the
decayed state, `S[i,j] += beta·k[i]·(v[i] − kS[j])` (the delta and
insert fused into one expression — algebraically identical to the
two-step form), then the output fold `o[i] = Σ_j S[j,i]·q[j]`.

## Mojo 1.2 conventions applied

- The first draft tried `Pointer[Float64].alloc(...)` as device
  scratch — doesn't exist on this driver path (the #112 lesson);
  replaced by the device-buffer slab.
- Loop indices `Int(...)`; device scalars Int32(...) at the enqueue.
- `S[i]` positional getitem works but warns — the slab indexing is
  fine for a scalar walk.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
kimi-delta-attention --skip-cuda` →
`PASS kimi-delta-attention (triton:PASS pytorch:PASS mojo:PASS)`.
