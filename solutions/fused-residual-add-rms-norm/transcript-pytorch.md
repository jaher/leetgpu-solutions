# PyTorch Transcript — Fused Residual Add + RMS Norm (LeetGPU #83, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): z = x + residual, per-row
RMS over C, scale by weight, fp32.

## Design

Five tensor ops: z = torch.add(x, residual); rms =
sqrt(mean(z*z, dim=1, keepdim=True) + eps); out.copy_(z.div(rms).mul(weight)).
add/div/mul have out= variants; relu-family doesn't (torch 2.14 out=
gaps lesson) — but here only copy_ is in-place, so no composition
constraints. The keepdim=True on the reduce is what makes z.div(rms)
broadcast correctly over (N, C) / (N, 1).

## Development

### Attempt 1: passed first try

Matches the fp64 reference at 1e-4 on all 8 shapes. The batch-
normalization (#40) in-place-direction lesson didn't bite here because
the normalize step is a single div by rms (not the invstd multiply trap).

## Result

PASS all 8 shapes. Files:
solutions/fused-residual-add-rms-norm/pytorch.py. Verified with
harness/test_phase2.py pytorch fused-residual-add-rms-norm.
