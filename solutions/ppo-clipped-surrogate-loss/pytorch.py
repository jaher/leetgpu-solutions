# PPO Clipped Surrogate Loss (LeetGPU #107) — pure PyTorch (no custom
# CUDA) on the GB10. output[0] = -mean(min(r*A, clip(r,1-e,1+e)*A)),
# r = exp(log_pi - log_pi_old). fp64 accumulation over the scalar
# (matches the fp64 harness reference; fp32 mean over 4.19M elements
# would drift past the 1e-4 bar). Output via copy_.
import torch


def solve(advantages: torch.Tensor, log_pi: torch.Tensor,
          log_pi_old: torch.Tensor, output: torch.Tensor, clip_eps: float,
          B: int, S: int):
    ad = advantages.double()
    r = torch.exp(log_pi.double() - log_pi_old.double())
    rc = r.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    L = torch.minimum(r * ad, rc * ad)
    output[0] = -L.mean()
