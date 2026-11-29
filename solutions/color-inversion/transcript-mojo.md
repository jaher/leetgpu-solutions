# color-inversion — Modular Mojo transcript

## Goal

LeetGPU #7 (easy), phase 2, Mojo path: in-place RGBA inversion on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-pixel over UInt8 pointers: three `255 - v` in-place
stores at 4p/4p+1/4p+2, alpha untouched. Block 256. First Mojo kernel
in the phase-2 set working on UInt8 device buffers (DType.uint8
end-to-end).

## Development

First try passed — UInt8 pointers/buffers work exactly like Float32 in
the established template (load/store arithmetic in UInt8, no promotion
pitfalls at 255-v).

## Verification

`python3 harness/test_phase2.py mojo color-inversion` → PASS (2 cases:
the statement example (exact 8-byte compare) and a 1,000,003-pixel
random payload with alpha-equality check — 0 mismatches).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton number
above (146 GB/s at 4096×5120).

## Teaching pass

- UInt8 device buffers (`DType.uint8`, `Pointer[UInt8, ...]`) slot into
  the same kernel template as Float32 — Mojo's dtype-generic pointers
  need no special handling.
- In-place mutation of a device buffer followed by copy-back verifies
  exactly like an out-buffer flow.
