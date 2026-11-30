# Phase-2 spec: connected-components (LeetGPU #79).
# label[v] = min vertex ID in v's component; undirected edges; exact
# int labels (DSU with min-root union + path compression reference).
# Perf N=1M, M=5M.
import torch


def _dsu_ref(src, dst, n):
    p = list(range(n))

    def find(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for a, b in zip(src, dst):
        ra, rb = find(a), find(b)
        if ra < rb:
            p[rb] = ra
        elif rb < ra:
            p[ra] = rb
    return [find(i) for i in range(n)]


def cases():
    cases = []
    fixed = [
        ([0, 1, 3], [1, 2, 4], 5),
        ([0], [0], 1),
        ([2, 2, 0, 1, 1], [2, 2, 1, 0, 1], 4),
    ]
    for s, d, n in fixed:
        src = torch.tensor(s, dtype=torch.int32, device="cuda")
        dst = torch.tensor(d, dtype=torch.int32, device="cuda")
        lab = torch.zeros(n, dtype=torch.int32, device="cuda")
        cases.append((src, dst, lab, n, len(s)))
    # path graph
    n = 1000
    src = torch.arange(n - 1, dtype=torch.int32, device="cuda")
    dst = src + 1
    lab = torch.zeros(n, dtype=torch.int32, device="cuda")
    cases.append((src, dst, lab, n, n - 1))
    # star
    n = 500
    src = torch.zeros(n - 1, dtype=torch.int32, device="cuda")
    dst = torch.arange(1, n, dtype=torch.int32, device="cuda")
    lab = torch.zeros(n, dtype=torch.int32, device="cuda")
    cases.append((src, dst, lab, n, n - 1))
    # random moderate
    g = torch.Generator(device="cuda").manual_seed(21)
    n, m = 50000, 200000
    src = torch.randint(0, n, (m,), device="cuda", generator=g).int()
    dst = torch.randint(0, n, (m,), device="cuda", generator=g).int()
    lab = torch.zeros(n, dtype=torch.int32, device="cuda")
    cases.append((src, dst, lab, n, m))
    return cases


def check(args):
    src, dst, lab, n, m = args
    s = src.cpu().tolist()
    d = dst.cpu().tolist()
    ref = _dsu_ref(s, d, n)
    got = lab.cpu().tolist()
    return got == ref
