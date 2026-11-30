# Phase-2 spec: radix-sort (LeetGPU #36, hard).
# Sort uint32 keys ascending, OUT-OF-PLACE (sorted into `output`;
# bare keys — stability is invisible, but LSD passes still require
# per-pass stability internally). Exact integer match. Cases mirror
# the CUDA spec: statement examples, extremes (0 / UINT32_MAX /
# 0x80000000), single, chunk boundary 4097, random 100k, clustered
# low-entropy 100k, and a reduced perf shape.
import torch


def cases():
    cases = []
    # statement examples
    a = torch.tensor([170, 45, 75, 90, 2, 802, 24, 66], dtype=torch.int64,
                     device="cuda")
    out = torch.full((8,), -1, dtype=torch.int64, device="cuda")
    cases.append((a, out, 8))
    b = torch.tensor([1, 4, 1, 3, 555, 1000, 2], dtype=torch.int64,
                     device="cuda")
    out = torch.full((7,), -1, dtype=torch.int64, device="cuda")
    cases.append((b, out, 7))
    # extremes
    v = torch.tensor([0xFFFFFFFF, 0, 0, 0xFFFFFFFF, 0x80000000, 1,
                      0x7FFFFFFF], dtype=torch.int64, device="cuda")
    out = torch.full((7,), -1, dtype=torch.int64, device="cuda")
    cases.append((v, out, 7))
    # single
    v = torch.tensor([42], dtype=torch.int64, device="cuda")
    out = torch.full((1,), -1, dtype=torch.int64, device="cuda")
    cases.append((v, out, 1))
    g = torch.Generator(device="cuda").manual_seed(36)
    # chunk boundary 4097
    v = torch.randint(0, 0x100000000, (4097,), device="cuda",
                      generator=g, dtype=torch.int64)
    out = torch.full((4097,), -1, dtype=torch.int64, device="cuda")
    cases.append((v, out, 4097))
    # random 100k full range
    v = torch.randint(0, 0x100000000, (100000,), device="cuda",
                      generator=g, dtype=torch.int64)
    out = torch.full((100000,), -1, dtype=torch.int64, device="cuda")
    cases.append((v, out, 100000))
    # clustered low-entropy (many duplicates)
    v = torch.randint(0, 256, (100000,), device="cuda", generator=g,
                      dtype=torch.int64)
    out = torch.full((100000,), -1, dtype=torch.int64, device="cuda")
    cases.append((v, out, 100000))
    # reduced perf shape 1M
    v = torch.randint(0, 0x100000000, (1000000,), device="cuda",
                      generator=g, dtype=torch.int64)
    out = torch.full((1000000,), -1, dtype=torch.int64, device="cuda")
    cases.append((v, out, 1000000))
    return cases


def check(args):
    inp, out, n = args
    keys_in = inp & 0xFFFFFFFF
    keys_out = out & 0xFFFFFFFF
    return torch.equal(keys_out, torch.sort(keys_in).values)
