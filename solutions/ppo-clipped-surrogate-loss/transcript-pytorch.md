# PyTorch Transcript — PPO Clipped Surrogate Loss (LeetGPU #107)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): same scalar loss.

## Design

Five ops in fp64: r = exp(log_pi.double() − log_pi_old.double());
rc = r.clamp(1−ε, 1+ε); L = torch.minimum(r·A, rc·A);
output[0] = −L.mean(). The .double() upcasts are the point — the
harness reference is fp64 and the 4.19M-element mean in fp32 would
drift past the 1e-4 scalar bar. minimum (not min) for the
elementwise form.

## Development

### Attempt 1: passed first try

All 6 spec cases pass; the statement example reproduces 0.075
exactly. The fp64-accumulation requirement was read off the CUDA spec
header ("fp64 reference + fp64 kernel accumulation") before writing
anything.

## Result

PASS all 6 shapes. Files:
solutions/ppo-clipped-surrogate-loss/pytorch.py. Verified with
harness/test_phase2.py pytorch ppo-clipped-surrogate-loss.
