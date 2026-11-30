# Phase-2 spec: kmeans-clustering (LeetGPU #20, hard).
# Lloyd's algorithm on 2D points: (1) assign each point to the nearest
# centroid (squared Euclidean, ties to LOWEST index via strict <),
# (2) recompute each centroid as the fp64 mean of its assigned points;
# empty clusters KEEP their previous centroid. Update runs even on the
# no-change iteration (final centroids = means of the final labels),
# then break. Labels must match EXACTLY; centroids 1e-2 + 1e-2 rel
# (fp32 arithmetic-order differences). Cases mirror the CUDA spec:
# statement example, k=n, k=1, duplicate points, far centroid (empty
# cluster), one iteration, 3-cluster k=5, moderate 20k k=8, perf 10k
# k=5 x30 (reduced shapes where the fp64 reference loop is slow).
import torch


def _reference(dx, dy, icx, icy, n, k, max_it):
    cxd = icx.double().clone()
    cyd = icy.double().clone()
    xd = dx.double()
    yd = dy.double()
    labels = torch.zeros(n, dtype=torch.int64, device="cuda")
    for it in range(max_it):
        changed = False
        for i in range(n):
            d = (xd[i] - cxd) ** 2 + (yd[i] - cyd) ** 2
            best = int(torch.argmin(d))
            if labels[i] != best:
                labels[i] = best
                changed = True
        sx = torch.zeros(k, dtype=torch.float64, device="cuda")
        sy = torch.zeros(k, dtype=torch.float64, device="cuda")
        cnt = torch.zeros(k, dtype=torch.int64, device="cuda")
        sx.scatter_add_(0, labels, xd)
        sy.scatter_add_(0, labels, yd)
        cnt.scatter_add_(0, labels, torch.ones(n, dtype=torch.int64,
                                                device="cuda"))
        for c in range(k):
            if cnt[c] > 0:
                cxd[c] = sx[c] / cnt[c]
                cyd[c] = sy[c] / cnt[c]
        if not changed:
            break
    return labels, cxd, cyd


def cases():
    cases = []
    # statement example: two obvious clusters
    dx = torch.tensor([1., 2., 8., 9.], device="cuda")
    dy = torch.tensor([1., 2., 8., 9.], device="cuda")
    icx = torch.tensor([1., 8.], device="cuda")
    icy = torch.tensor([1., 8.], device="cuda")
    lab = torch.full((4,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((2,), 777.0, device="cuda")
    fcy = torch.full((2,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, 4, 2, 10))
    # k = n: every point its own centroid
    n = 8
    v = torch.arange(n, device="cuda", dtype=torch.float32)
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((n,), 777.0, device="cuda")
    fcy = torch.full((n,), 777.0, device="cuda")
    cases.append((v.clone(), v.clone(), v.clone(), v.clone(), lab, fcx,
                  fcy, n, n, 5))
    # k = 1: centroid = mean of all points
    g = torch.Generator(device="cuda").manual_seed(20)
    n = 100
    dx = torch.randn(n, device="cuda", generator=g)
    dy = torch.randn(n, device="cuda", generator=g)
    icx = torch.zeros(1, device="cuda")
    icy = torch.zeros(1, device="cuda")
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((1,), 777.0, device="cuda")
    fcy = torch.full((1,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, n, 1, 3))
    # duplicate points (exact distance ties)
    n = 32
    dx = (torch.arange(n, device="cuda") % 2).float()
    dy = dx.clone()
    icx = torch.tensor([0., 1.], device="cuda")
    icy = torch.tensor([0., 1.], device="cuda")
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((2,), 777.0, device="cuda")
    fcy = torch.full((2,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, n, 2, 10))
    # empty cluster: centroid initialized far from all data
    n = 64
    dx = torch.randn(n, device="cuda", generator=g) * 0.1
    dy = torch.randn(n, device="cuda", generator=g) * 0.1
    icx = torch.tensor([0., 100.], device="cuda")
    icy = torch.tensor([0., 100.], device="cuda")
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((2,), 777.0, device="cuda")
    fcy = torch.full((2,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, n, 2, 10))
    # one iteration
    n = 256
    dx = torch.randn(n, device="cuda", generator=g)
    dy = torch.randn(n, device="cuda", generator=g)
    icx = torch.tensor([-2., 2.], device="cuda")
    icy = torch.tensor([-2., 2.], device="cuda")
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((2,), 777.0, device="cuda")
    fcy = torch.full((2,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, n, 2, 1))
    # random 3 clusters, k=5
    n = 512
    cl = torch.arange(n, device="cuda") % 3
    dx = torch.randn(n, device="cuda", generator=g) + cl.float() * 20
    dy = torch.randn(n, device="cuda", generator=g) + cl.float() * 20
    icx = torch.tensor([0., 5., 10., 15., 20.], device="cuda")
    icy = torch.tensor([0., 5., 10., 15., 20.], device="cuda")
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((5,), 777.0, device="cuda")
    fcy = torch.full((5,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, n, 5, 30))
    # moderate: 20k points k=8 (reference loop per point is slow —
    # reduced to 2k here)
    n = 2000
    dx = torch.randn(n, device="cuda", generator=g) * 5
    dy = torch.randn(n, device="cuda", generator=g) * 5
    icx = torch.tensor([(c - 4) * 3.0 for c in range(8)], device="cuda")
    icy = torch.tensor([(c % 3) * 2.0 for c in range(8)], device="cuda")
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((8,), 777.0, device="cuda")
    fcy = torch.full((8,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, n, 8, 30))
    # perf shape: 10k points k=5 30 iters (reduced to 2k points)
    n = 2000
    cl = torch.arange(n, device="cuda") % 5
    dx = torch.randn(n, device="cuda", generator=g) + cl.float() * 10
    dy = torch.randn(n, device="cuda", generator=g) + cl.float() * 10
    icx = torch.tensor([-5., 0., 5., 10., 15.], device="cuda")
    icy = torch.tensor([-5., 0., 5., 10., 15.], device="cuda")
    lab = torch.full((n,), -777, dtype=torch.int32, device="cuda")
    fcx = torch.full((5,), 777.0, device="cuda")
    fcy = torch.full((5,), 777.0, device="cuda")
    cases.append((dx, dy, icx, icy, lab, fcx, fcy, n, 5, 30))
    return cases


def check(args):
    dx, dy, icx, icy, lab, fcx, fcy, n, k, max_it = args
    rl, rcx, rcy = _reference(dx, dy, icx, icy, n, k, max_it)
    labels_ok = torch.equal(lab.long(), rl)
    cent_ok = (torch.allclose(fcx, rcx.float(), atol=1e-2, rtol=1e-2) and
               torch.allclose(fcy, rcy.float(), atol=1e-2, rtol=1e-2))
    return labels_ok and cent_ok
