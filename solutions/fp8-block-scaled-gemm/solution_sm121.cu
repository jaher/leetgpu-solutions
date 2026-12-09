// sm121 variant: includes the arch-independent implementation plus the
// round-19 e4m3 mma.sync tensor path (compiled only for -arch=sm_121 by
// harness/multiarch.sh). The 2026-12-01 "QMMA write-back hazard" was a
// fragment-layout bug (the e4m3 A layout differs from the f16 tiles); with
// the probed layout the tensor path is exact — see transcript.
#include "solution_common.cuh"
