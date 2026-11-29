# Ordinary Least Squares — Mojo transcript (LeetGPU #33)

**Spec**: beta = (X^T X)^{-1} X^T y, tol 1e-2 abs + 1e-2 rel.

## Structure

- `gram_kernel` — one block per feature i, launched `block_dim=(f,)`:
  thread j >= i computes G[i,j] (fp64 accumulate over n), thread 0
  computes b[i]. No atomics needed — every output has exactly one
  owner thread.
- `mirror_kernel` — upper -> lower triangle, one block per row.
- `cholesky_solve_host` — fp64 Cholesky + forward/backward triangular
  solves on the host (scratch via `enqueue_create_host_buffer`), then
  an independent Gaussian-elimination reference in the same file for
  the self-check (both fp64; tolerance 1e-2+1e-2·|ref|).

Cases: the CUDA spec's shapes — n=5/F=3, n=256/F=8 (noisy),
n=4096/F=128 (exact y), n=32/F=32 (perf shape, random y).

## Mojo 1.2 lessons hit this round

- `UnsafePointer` is deprecated AND needs an explicit origin param —
  host scratch goes through `ctx.enqueue_create_host_buffer[DType.
  float64]` + `ctx.synchronize()` instead (no `.alloc` on Pointer in
  the driver path).
- `HostBuffer` does NOT convert to `Pointer[...]` — helper functions
  taking host buffers must type them `HostBuffer` (import from
  `max.gpu.host`), and stores need the buffer's own `Scalar[dtype]`:
  pass the output buffer's dtype as a function parameter
  (`cholesky_solve_host[bdtype: DType]`) and store
  `Scalar[bdtype](value)`.
- HostBuffer loads return `Scalar[dtype]`, not `Float64` — every
  arithmetic use needs an explicit `Float64(...)` cast.
- `ref` is a reserved/unknown name in this context (renamed `refb`);
  inline `if cond {a} else {b}` expressions don't exist — use a
  statement `if`.

## Result

```
case n=5 F=3 ok
case n=256 F=8 ok
case n=4096 F=128 ok
case n=32 F=32 ok
== ordinary-least-squares: mojo PASS
PASS ordinary-least-squares (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh ordinary-least-squares`.
