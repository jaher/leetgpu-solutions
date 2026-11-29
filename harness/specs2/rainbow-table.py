# Phase-2 spec: rainbow-table (LeetGPU #24).
# Apply the FNV-1a hash (4 byte rounds over the 32-bit value, truncated to
# 32 bits) R times to each int32 element; output uint32 bit-pattern equal
# to the final int32. Exact compare (atol=rtol=0 upstream).
import torch

FNV_PRIME = 16777619
OFFSET_BASIS = 2166136261


def fnv1a_hash(x):
    x_int = x.to(torch.int64)
    hash_val = torch.full_like(x_int, OFFSET_BASIS, dtype=torch.int64)
    for byte_pos in range(4):
        byte = (x_int >> (byte_pos * 8)) & 0xFF
        hash_val = (hash_val ^ byte) * FNV_PRIME
        hash_val = hash_val & 0xFFFFFFFF
    return hash_val


def cases():
    cases = []
    fixed = [
        (torch.tensor([100], device="cuda", dtype=torch.int32), 1),
        (torch.tensor([100, 200], device="cuda", dtype=torch.int32), 1),
        (torch.tensor([123, 456, 789], device="cuda", dtype=torch.int32), 2),
        (torch.tensor([0, 1, 2147483647], device="cuda", dtype=torch.int32), 3),
        (torch.tensor([1, 2, 3, 4, 5], device="cuda", dtype=torch.int32), 1),
    ]
    for t, r in fixed:
        o = torch.zeros(t.numel(), device="cuda", dtype=torch.uint32)
        cases.append((t, o, t.numel(), r))
    for n, r in [(1024, 50), (10000, 8), (5_000_000, 10)]:
        t = torch.randint(0, 2147483647 + 1, (n,), device="cuda", dtype=torch.int32)
        o = torch.zeros(n, device="cuda", dtype=torch.uint32)
        cases.append((t, o, n, r))
    return cases


def check(args):
    inp, o, n, r = args
    current = inp
    for _ in range(r):
        current = fnv1a_hash(current).to(torch.int32)
    return torch.equal(o, current.view(torch.uint32))
