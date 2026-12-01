// sm121 variant: includes the arch-independent implementation.
// Compiled only for -arch=sm121 by harness/multiarch.sh.
// The mma.sync e4m3 tensor-core path (T51) was built and measured this round:
// 1.55x-class potential, but the GB10 QMMA write-back hazard (stale
// accumulator reads by FFMA consumers, nondeterministic at -O2 with
// concurrent blocks) fails the perf-shape check — see transcript round
// 2026-12-01. The fp32-LUT regblock stands.
#include "solution_common.cuh"
