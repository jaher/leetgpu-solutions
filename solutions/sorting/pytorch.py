# Sorting (LeetGPU #15, hard) — PyTorch on the GB10.
# Ascending fp32 sort, in-place (result back into `data`), N up to 1M.
# The CUDA harness compares bitwise under IEEE total order (via the
# sign-magnitude uint32 transform), which is stricter than value order:
# -0.0 must precede +0.0. torch.sort on values treats -0.0 == +0.0 and
# may emit either — so the sort runs in KEY space: transform each float
# to its order-preserving uint32 key, sort the keys, invert the
# transform. torch.sort is stable, giving index-ordered ties.
import torch


def solve(data: torch.Tensor, n: int):
    u = data.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (u >> 31) & 1
    keys = torch.where(sign == 1, ~u & 0xFFFFFFFF, u | 0x80000000)
    sk = torch.sort(keys).values
    # invert: key >= 0x80000000 was a non-negative float (bits key &
    # 0x7FFFFFFF), else a negative float (~bits)
    outk = torch.where(sk >= 0x80000000, sk & 0x7FFFFFFF, ~sk & 0xFFFFFFFF)
    data.copy_(outk.to(torch.int32).view(torch.float32))
