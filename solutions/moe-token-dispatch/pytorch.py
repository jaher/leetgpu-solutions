# MoE token dispatch (LeetGPU #91, medium) — PyTorch on the GB10.
# Stable per-expert compaction: argsort of expert_idx (STABLE keeps
# ascending token order within each expert), then segment assignment
# — token_counts from bincount, destination rows from the sorted
# order with a per-expert running offset via cumsum of the sorted
# counts. Zero-fill beyond counts.
import torch


def solve(x: torch.Tensor, expert_idx: torch.Tensor,
          dispatched_x: torch.Tensor, token_counts: torch.Tensor,
          T: int, D: int, E: int, capacity: int):
    order = torch.argsort(expert_idx, stable=True)     # (T,) token ids
    counts = torch.bincount(expert_idx, minlength=E)   # (E,)
    # destination slot for each sorted token: expert base + rank
    # within its expert group
    offs = torch.cumsum(counts, 0) - counts            # exclusive base
    sorted_ei = expert_idx[order]
    rank = torch.arange(T, device="cuda") - offs[sorted_ei]
    dest_e = sorted_ei
    dest_r = rank
    # scatter: dispatched_x[e, r] = x[order[idx]]
    dx = dispatched_x.view(E * capacity, D)
    dx.zero_()
    flat_dest = dest_e * capacity + dest_r
    dx[flat_dest] = x[order]
    token_counts.copy_(counts)
