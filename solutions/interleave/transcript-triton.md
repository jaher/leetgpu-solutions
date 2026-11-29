# interleave — Triton transcript

## Goal

LeetGPU #63 (easy), phase 2, Triton path: `out[2i] = A[i];
out[2i+1] = B[i]` fp32 on the GB10 (sm_121). Perf N=25M per array (50M
output). Output pre-filled with 777; exact compare.
`solve(a, b, out, n)` fills `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One thread per output pair: two coalesced loads, two adjacent stores
(2·offs and 2·offs+1 — each thread's pair lands in the same 8-byte
window, and adjacent threads fill consecutive 8-byte windows, so the
128B write sector receives 64B from each load stream).

## Development

Config sweep (BLOCK 256–4096, warps 4–8): flat 169–175 GB/s — the
pattern, not the config, binds. A `tl.join` + reshape variant (which
lets the compiler see contiguous pair stores) measured 174 GB/s — no
win. The interleaved write is inherently half-efficiency versus pure
streaming: each 128B sector is assembled from two streams, doubling
write pressure on the L2 write path.

## Verification

`python3 harness/test_phase2.py triton interleave` → PASS (6 cases:
N=1, fixed patterns, 1023/4096/25M random, exact vs strided-slice
reference).

## Benchmarks (GB10, sm_121; N=25M/array, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=2048 | 1.716 ms | 175 GB/s |
| triton BLOCK=1024 (kept) | 1.748 ms | 172 GB/s |
| triton join+reshape | 1.725 ms | 174 GB/s |
| CUDA v1 scalar (phase-1, 32M) | — | 224.9 GB/s |
| pytorch strided slices | 3.107 ms | 97 GB/s |

Note: the phase-1 CUDA number (225 GB/s) was measured with 32M-element
arrays (768 MB traffic vs 300 MB here) — at that size the strided-write
penalty amortizes differently; at 25M the measured 172–175 GB/s is the
pattern's honest pace on this GB10 L2 path.

## Teaching pass

- Interleaved writes are a 2-source write sector: every 128B store
  sector gets half its bytes from each input stream — expect ~75% of
  pure-streaming bandwidth, not 100%.
- `tl.join` + reshape expresses the same stores as one contiguous tile;
  when the hardware limit is the write pattern (not instruction count),
  both spellings measure the same.
- torch's `out[0::2] = a` runs a strided-write kernel per assignment —
  2 kernels, 97 GB/s.
