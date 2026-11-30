# Phase-2 spec: hamming-top-k (LeetGPU #122, medium).
# k nearest 256-bit codes under Hamming distance; output = indices of
# the k smallest distances, ascending by distance, ties by lower
# index (stable). codes (8N, int32) raw bit patterns; query (8,).
# fp64-free — exact int logic. Reference: torch popcount via
# unpackbits on a uint8 view, then a stable argsort of (dist, index).
# Cases: the two statement examples (hand-checked), N=1, k=N, k=1,
# all-identical codes, distance extremes (0 and 256), moderate random.
import torch


def _popcount_dist(query, codes, N):
    q = query.to(torch.int64) & 0xFFFFFFFF
    c = codes.view(N, 8).to(torch.int64) & 0xFFFFFFFF
    dist = torch.zeros(N, dtype=torch.int64, device=codes.device)
    for w in range(8):
        x = (q[w] ^ c[:, w])
        # popcount via bit tricks on int64
        x = x - ((x >> 1) & 0x5555555555555555)
        x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
        dist += (x * 0x0101010101010101) >> 56
    return dist


def _reference(codes, query, output, N, k):
    dist = _popcount_dist(query, codes, N)
    # stable argsort by distance: ties -> lower index first
    order = torch.argsort(dist, stable=True)[:k]
    return order.to(torch.int32)


def _case(codes, query, N, k):
    out = torch.full((k,), -1, dtype=torch.int32, device="cuda")
    return (codes, query, out, N, k)


def cases():
    cases = []
    # statement example 1
    codes = torch.tensor([1, 2, 3, 0, 0, 0, 0, 0,
                          0, 2, 3, 0, 0, 0, 0, 0,
                          7, 0, 3, 0, 0, 0, 0, 0,
                          1, 3, 2, 0, 0, 0, 0, 0,
                          1, 2, 2, 0, 0, 0, 0, 0], dtype=torch.int32,
                         device="cuda")
    query = torch.tensor([1, 2, 3, 0, 0, 0, 0, 0], dtype=torch.int32,
                         device="cuda")
    cases.append(_case(codes, query, 5, 2))
    # statement example 2 (includes -1 = all-ones pattern)
    codes = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0,
                          0, 0, 0, 0, 0, 0, 0, 0,
                          -1, 0, 0, 0, 0, 0, 0, 0,
                          0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.int32,
                         device="cuda")
    query = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32,
                         device="cuda")
    cases.append(_case(codes, query, 4, 2))
    g = torch.Generator(device="cpu").manual_seed(122)
    # N=1
    codes = torch.randint(-2**31, 2**31 - 1, (8,), generator=g,
                          dtype=torch.int64).to(torch.int32).to("cuda")
    cases.append(_case(codes, query, 1, 1))
    # k = N
    N = 16
    codes = torch.randint(-2**31, 2**31 - 1, (8 * N,), generator=g,
                          dtype=torch.int64).to(torch.int32).to("cuda")
    q = torch.randint(-2**31, 2**31 - 1, (8,), generator=g,
                      dtype=torch.int64).to(torch.int32).to("cuda")
    cases.append(_case(codes, q, N, N))
    # distance extremes: identical code (0) and complement (256)
    codes = torch.tensor([1, 2, 3, 0, 0, 0, 0, 0,
                          -1, -1, -1, -1, -1, -1, -1, -1,
                          1, 2, 3, 0, 0, 0, 0, 0], dtype=torch.int32,
                         device="cuda")
    cases.append(_case(codes, query, 3, 3))
    # all-identical codes: indices 0..k-1 in order
    N = 8
    codes = torch.tensor([5, 6, 7, 8, 0, 0, 0, 0]).repeat(N, 1).flatten() \
        .to(torch.int32).to("cuda")
    q = torch.tensor([5, 6, 7, 8, 0, 0, 0, 0], dtype=torch.int32,
                     device="cuda")
    cases.append(_case(codes, q, N, 4))
    # moderate random: N=4096, k=64
    N = 4096
    codes = torch.randint(-2**31, 2**31 - 1, (8 * N,), generator=g,
                          dtype=torch.int64).to(torch.int32).to("cuda")
    q = torch.randint(-2**31, 2**31 - 1, (8,), generator=g,
                      dtype=torch.int64).to(torch.int32).to("cuda")
    cases.append(_case(codes, q, N, 64))
    return cases


def check(args):
    codes, query, output, N, k = args
    want = _reference(codes, query, output, N, k)
    got = output
    ok = bool((got == want).all().item()) and not (got == -1).any().item()
    return ok
