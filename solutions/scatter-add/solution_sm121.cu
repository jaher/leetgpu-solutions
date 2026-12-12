// sm121 variant: includes the arch-independent implementation.
// Compiled only for -arch=sm_121 by harness/multiarch.sh.
//
// NOTE (round 26): this file used to be a standalone COPY of the two-kernel
// design, so editing solution_common.cuh had no effect on the GB10 build —
// the grouped-by-destination restructure measured -28.7% in a probe and 0%
// here until this include was added. row-argmax has the same stale-copy
// shape (its sm121 is byte-identical to common); the other three sm121 files
// that lack the include (fused-gate-up-silu, gemm, matrix-multiplication)
// define genuinely arch-specific kernels and are correct as they are.
#include "solution_common.cuh"
