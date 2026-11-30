# Linear attention (LeetGPU #56, hard) — PyTorch on the GB10.
# O = phi(Q)(phi(K)^T V) / (phi(Q) · sum_j phi(K_j)), phi = ELU+1.
# The associativity trick: KV = phi(K)^T V (d×d) and ksum (d) once,
# then every query row is a matvec + dot — O(M d^2) instead of
# O(M^2 d). fp64 throughout (M up to 10k-term reductions), downcast
# once at the end.
import torch


def _phi(x):
    return torch.where(x > 0, x + 1.0, torch.exp(x))


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, d: int):
    Qp = _phi(Q.double())
    Kp = _phi(K.double())
    KV = Kp.t() @ V.double()
    ksum = Kp.sum(dim=0)
    num = Qp @ KV
    den = Qp @ ksum
    output.copy_((num / den[:, None]).float())
