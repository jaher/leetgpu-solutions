# Monte Carlo integration (LeetGPU #35) — Triton on the GB10 (sm_121).
# result = (b-a) * mean(y_samples). Two-kernel partials reduction (the
# softmax #5 winner): per-block partial sums in fp32, one-block final
# reduce, host scales by (b-a)/N and writes the result scalar.
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(part_ptr + pid, tl.sum(x))


def solve(y_samples: torch.Tensor, result: torch.Tensor,
          a: float, b: float, n_samples: int):
    BLOCK = 1024
    grid = ((n_samples + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=y_samples.device, dtype=torch.float32)
    _partial_kernel[grid](y_samples, part, n_samples, BLOCK=BLOCK)
    # fold the partials on the host in fp64 (nb up to ~9766; deterministic,
    # and sidesteps the second-level block-size rule entirely)
    s = part.double().sum().item()
    result.fill_(float((b - a)) * s / n_samples)
