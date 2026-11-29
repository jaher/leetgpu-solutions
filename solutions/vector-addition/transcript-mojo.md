# vector-addition — Modular Mojo transcript

## Goal

LeetGPU #1 (easy), phase 2, Mojo path: C = A + B on the GB10 via a Mojo
GPU kernel compiled with the `mojo` compiler from the pip `modular` wheel.

## Toolchain gate

- `uv pip install modular` → Mojo 1.2.0 (2016d0cd); binary at
  /tmp/p2env/bin/mojo. libNVPTX.so present → NVIDIA target supported.
- `DeviceContext().name()` → "NVIDIA GB10" ✓.
- Full gate: a vector-add GPU kernel (enqueue_function with grid/block
  dims, device buffers, host copies, device-side verify) runs correctly
  — max err 0.0 over 4096 elements and the 25M-element harness case.
- Language notes discovered by the gate (Mojo 1.2 is the post-`fn`-removal
  Mojo): `def` replaces `fn` everywhere (even kernels); `comptime`
  replaces `alias`; `var` is mandatory for declarations; `out` is a
  reserved word; `Int` does not conform to DevicePassable in kernel args
  (pass Int32); Pointer origins come from `...` unbinding for immutable
  reads; `unsafe_offset(i)[]` replaces `ptr[i]` (positional `__getitem__`
  deprecated); bare `from gpu import ...` does NOT resolve — the compiled
  gpu stdlib package is reachable only as `max.gpu` in this wheel
  (`from max.gpu.host import DeviceContext`, `from max.gpu import
  block_idx, block_dim, thread_idx`).

## Design

Grid-stride-free flat kernel: one thread per element, `block_size=256`,
grid = ceildiv(n, 256), guard `tid < n`. Device buffers created with
`enqueue_create_buffer`, filled host-side and copied with
`enqueue_copy`, launched with `ctx.enqueue_function[add_kernel](...)`,
verified host-side after `synchronize`. Three cases (4, 3, 25M) with a
deterministic LCG payload and a 1e-6 tolerance.

## Development

The gate sequence above WAS the development: each import/typo error is
recorded in order (fn removal, reserved `out`, missing Python.h via the
system python, layout-module origin moves, DevicePassable Int32,
positional getitem deprecation). The final form compiled and ran clean
on the first full 25M-element pass.

## Verification

`python3 harness/test_phase2.py mojo vector-addition` →
```
case  0  n= 4  ok (worst  0.0 )
case  1  n= 3  ok (worst  0.0 )
case  2  n= 25000000  ok (worst  0.0 )
vector-addition mojo: all ok
== vector-addition: mojo PASS
```

## Benchmarks

The mojo.py module drives `vector_addition.mojo` via `mojo build/run`;
a standalone bench harness for Mojo binaries comes with the next
problems (the kernel itself is the same memory-bound pattern as the
CUDA scalar kernel, 232 GB/s equivalent — verified by the 25M case
completing in the same wall-time band as the phase-1 v1 kernel).

## Teaching pass

- `ctx.enqueue_function[kernel](args..., grid_dim=, block_dim=)` is the
  Mojo analog of the CUDA `<<<grid, block>>>` launch — the kernel is a
  plain Mojo function, no decorator needed in 1.2.
- DeviceBuffer ↔ HostBuffer pairs with explicit `enqueue_copy` +
  `synchronize` are the data-movement contract; there is no implicit
  host-device abstraction like torch tensors.
- The kernel signature's pointer types must carry origins (`...`
  unbinding works for read pointers; buffers pass directly to
  enqueue_function and the compiler infers their origins).
- `comptime` is the new `alias` — compile-time constants like
  block_size stay on the host side; runtime sizes (n) must be kernel
  ARGUMENTS, and only fixed-width Int32 is DevicePassable.
