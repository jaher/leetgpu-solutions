# Hamming Top-K (LeetGPU #122, medium) — PyTorch.
# Popcount distance over 8 int32 words (sign bit counts: XOR on the
# bit patterns via int64 view masking), then stable argsort by
# distance (ties -> lower index), take k. Exact int logic.
import torch


def solve(codes, query, output, N, k):
    q = query.to(torch.int64) & 0xFFFFFFFF
    c = codes.view(N, 8).to(torch.int64) & 0xFFFFFFFF
    dist = torch.zeros(N, dtype=torch.int64, device=codes.device)
    for w in range(8):
        x = q[w] ^ c[:, w]
        x = x - ((x >> 1) & 0x5555555555555555)
        x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
        dist += (x * 0x0101010101010101) >> 56
    order = torch.argsort(dist, stable=True)[:k]
    output.copy_(order.to(torch.int32))
