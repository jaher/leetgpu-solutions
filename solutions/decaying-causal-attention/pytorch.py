# Decaying causal attention (LeetGPU #92, medium) — PyTorch on the
# GB10. output = (Q K^T/sqrt(D) ⊙ mask) V with mask[n,m] =
# gamma^(n-m) for m <= n else 0 — no softmax. The decay matrix
# gamma^(n-m) is built once (pow on the (N, N) difference grid) and
# the whole product is three fp64 matmuls/masks. gamma^0 = 1 on the
# diagonal, gamma=1 gives the pure causal sum.
import torch


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, seq_len: int, d_model: int,
          gamma: float):
    scale = 1.0 / (d_model ** 0.5)
    idx = torch.arange(seq_len, device="cuda")
    diff = (idx[:, None] - idx[None, :]).double()
    mask = torch.where(diff >= 0, torch.pow(gamma, diff),
                       torch.zeros((), dtype=torch.float64,
                                   device="cuda"))
    S = (Q.double() @ K.double().t()) * scale * mask
    output.copy_((S @ V.double()).float())
