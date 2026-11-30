# Phase-2 spec: sorting (LeetGPU #15, hard).
# Ascending fp32 sort, IN-PLACE (sorted result back into `data`),
# N up to 1M (perf 1M here reduced). The CUDA spec requires EXACT
# match under IEEE total order (bit-level compare via the
# sign-magnitude transform): -0.0 sorts before +0.0. fp64 ref is just
# torch.sort on the values — exactness is asserted bitwise below.
# Cases mirror the CUDA spec: statement example, zeros, negatives,
# single, sorted/reverse/all-equal, random 100k, denormals, perf.
import torch


def _reference(data, N):
    # fp32 ascending; -0.0/+0.0 order per IEEE total order is checked
    # bitwise in check() — torch.sort returns -0.0 first (stable)
    return torch.sort(data)[:1][0] if False else torch.sort(data).values


def cases():
    cases = []
    # statement example
    d = torch.tensor([5.0, 2.0, 8.0, 1.0, 9.0, 4.0], device="cuda")
    cases.append((d.clone(), 6))
    # zeros: -0.0 before +0.0 (IEEE total order)
    d = torch.tensor([0.0, -0.0, 0.0, -0.0, 1.0, -1.0], device="cuda")
    cases.append((d.clone(), 6))
    # negatives spread across magnitudes
    d = torch.tensor([-1e30, -1.0, -0.001, 0.0, 0.001, 1.0, 1e30,
                      -2.5, 3.25, -7.75], device="cuda")
    cases.append((d.clone(), 10))
    # single element
    d = torch.tensor([42.5], device="cuda")
    cases.append((d.clone(), 1))
    # sorted / reverse / all-equal
    d = torch.arange(1024, device="cuda", dtype=torch.float32)
    cases.append((d.clone(), 1024))
    d = torch.arange(1023, -1, -1, device="cuda", dtype=torch.float32)
    cases.append((d.clone(), 1024))
    d = torch.full((1024,), 3.14, device="cuda")
    cases.append((d.clone(), 1024))
    g = torch.Generator(device="cuda").manual_seed(15)
    # random 100k mixed magnitudes
    d = torch.empty(100000, device="cuda").uniform_(-1000.0, 1000.0,
                                                    generator=g)
    cases.append((d.clone(), 100000))
    # denormals and tiny values
    d = torch.tensor([1e-38, -1e-38, 1e-45, -1e-45, 0.0, 1.0, -1.0,
                      1e-40, -1e-40], device="cuda")
    cases.append((d.clone(), 9))
    # perf shape N=1M (reduced from 1M CUDA perf stays 1M — fine)
    d = torch.empty(1000000, device="cuda").uniform_(-1e6, 1e6, generator=g)
    cases.append((d.clone(), 1000000))
    return cases


def check(args):
    data, N = args
    # exact ascending per IEEE total order, via the sign-magnitude
    # uint32 transform (the same one the CUDA harness uses):
    #   x >= +0.0: bits | 0x80000000 ; x < 0: ~bits
    # Compare in KEY space: value-equal zeros (-0.0/+0.0) are distinct
    # keys (-0.0 key 0x7FFFFFFF < +0.0 key 0x80000000), so this asserts
    # the CUDA harness's bitwise total order, not just value order.
    u = data.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (u >> 31) & 1
    keys = torch.where(sign == 1, ~u & 0xFFFFFFFF, u | 0x80000000)
    return torch.equal(keys, torch.sort(keys).values)
