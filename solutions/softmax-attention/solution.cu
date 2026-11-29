// Thin forwarder: the harness compiles this file with -arch=sm_121; the GB10
// implementation lives in solution_sm121.cu. Per-arch files:
//   solution_sm90.cu  — H100/H200 variant (compiled -arch=sm_90a by harness/multiarch.sh)
//   solution_sm100.cu — B200 variant      (compiled -arch=sm_100a by harness/multiarch.sh)
//   solution_sm121.cu — GB10 variant      (this is what harness/test.sh runs)
#include "solution_sm121.cu"
