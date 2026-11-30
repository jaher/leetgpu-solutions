# Mojo Transcript — Grouped GEMM (LeetGPU #99, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulate; group derived per thread
via binary search over device-side offsets.

## Design

One THREAD per (m, n) (grid (mtotal, N), block_dim=1): the thread
binary-searches group_offsets for its row (lo/hi over [0, G)), then
folds A[m,:]·B[g][:,n] over K in fp64. Rows in empty groups exist
only if some group covers them — with offsets covering [0, M_total]
every row maps to exactly one non-empty group, so empty groups
naturally write nothing. Offsets are read from device memory (copied
once) — no host sync in the kernel path.

## Development

### Attempt 1: host-buffer pointer passed across allocations read garbage

The first design passed a main-allocated host buffer of group sizes
(raw unsafe_ptr) into run_case, which then allocated MORE host
buffers (ha/hb/hc/hoff) before reading the sizes — the sizes pointer
returned garbage (1028711776 = float bits ~0.05, i.e. reused pooled
memory). Bisected via staged prints: the garbage appeared in hoff
immediately after the hoff-from-sizes fill, before any kernel ran.
Host-buffer memory is pooled/reused by the allocator; a raw pointer
captured earlier is NOT stable across intervening host allocations
(device buffers are fine — enqueue_copy'd data is what crosses
boundaries).

### Attempt 2 (after List[Int]/InlineArray also unavailable in 1.2):
offsets passed as SCALAR Int parameters (o0..o8, unused lanes guarded
by G) — sidesteps the lifetime issue entirely. All 5 self-check
shapes pass.

### Lesson

Two Mojo 1.2 gaps hit back-to-back: List[Int](...) construction not
viable, InlineArray not in the build. And the deep one: host-buffer
pointers are only stable while no new host allocations interleave —
anything passed by raw pointer must be read BEFORE the callee
allocates, or not passed by pointer at all. Scalars or device buffers
are the safe carriers.

## Result

PASS all 5 self-check shapes. Files:
solutions/grouped-gemm/grouped_gemm.mojo, mojo.py. Verified with
harness/test_phase2.py mojo grouped-gemm and
tests/run_exercise.sh grouped-gemm.
