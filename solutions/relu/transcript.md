# Transcript — ReLU (LeetGPU #21, easy)

*Reconstructed from the session's harness output and git history (commit
2346611).*

## Goal

LeetGPU challenge 21: `output[i] = max(input[i], 0)` elementwise, float32,
out-of-place, N up to 25M. Signature:

```c
extern "C" void solve(const float* input, float* output, int N);
```

Tolerance atol=rtol=1e-5.

## Design

Canonical elementwise kernel: 256 threads/block, `(N+255)/256` grid, `i < N`
guard. `input[i] > 0.0f ? input[i] : 0.0f` — note the strict `>` matches
`torch.relu(-0.0) = 0.0` and passes -0.0 through as 0 either way.

NaN behavior: `fmaxf(NaN, 0)` returns 0 in CUDA (fmaxf ignores NaN), while
the ternary `NaN > 0 ? NaN : 0` also yields 0. The upstream functional tests
don't include NaNs, so both forms agree with the reference.

## Development

```
$ ./harness/test.sh relu
== relu
PASS
```

First try. Harness: N ∈ {1,2,3,5,16,255,1024,10000,25000000}, inputs uniform
[-100,100), CPU reference `h[i] > 0 ? h[i] : 0`, tolerance 1e-5/1e-5.

## Verification

```
$ ./harness/test.sh relu
== relu
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Nothing to it beyond the elementwise pattern — which is the point: relu is
  the reference implementation of "one thread, one element, guard the tail."
- If perf ever mattered, the move is `float4` vectorization (4 outputs per
  thread with an aligned fast path + scalar tail), not different math.
