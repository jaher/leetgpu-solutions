# Phase-2 spec: non-max-suppression (LeetGPU #117, hard).
# Greedy NMS: order by score desc (ties by increasing index); walk the
# order, keep unsuppressed boxes, suppress later-in-order boxes with
# IoU STRICTLY > threshold. keep indexed by original order; every
# entry written. IoU per the statement formulas (clamped w, h).
# fp64 reference logic on ints, tol exact (integer outputs).
# Cases: the statement example (hand-checked), N=1, all-disjoint,
# all-identical, equal scores (tie order), negative coords, moderate
# random with clustered boxes.
import torch


def _reference(boxes, scores, thr, N):
    bx = boxes.double()
    areas = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
    # stable argsort by -score: ties resolve to increasing index
    order = torch.argsort(-scores.double(), stable=True)
    keep = torch.zeros(N, dtype=torch.int32, device=boxes.device)
    suppressed = torch.zeros(N, dtype=torch.bool, device=boxes.device)
    for oi in range(N):
        i = order[oi].item()
        if suppressed[i]:
            continue
        keep[i] = 1
        for oj in range(oi + 1, N):
            j = order[oj].item()
            if suppressed[j]:
                continue
            w = min(bx[i, 2], bx[j, 2]) - max(bx[i, 0], bx[j, 0])
            h = min(bx[i, 3], bx[j, 3]) - max(bx[i, 1], bx[j, 1])
            w = max(torch.tensor(0.0, device=boxes.device), w)
            h = max(torch.tensor(0.0, device=boxes.device), h)
            inter = w * h
            union = areas[i] + areas[j] - inter
            iou = inter / union
            if iou > thr:
                suppressed[j] = 1
    return keep


def _case(boxes, scores, thr, N):
    keep = torch.full((N,), -1, dtype=torch.int32, device="cuda")
    return (boxes, scores, keep, float(thr), N)


def cases():
    cases = []
    # statement example
    boxes = torch.tensor([
        [0., 0., 40., 40.], [5., 5., 45., 45.], [60., 0., 100., 40.],
        [65., 5., 105., 45.], [30., 50., 70., 90.], [35., 55., 75., 95.]],
        device="cuda")
    scores = torch.tensor([0.90, 0.75, 0.95, 0.60, 0.55, 0.50], device="cuda")
    cases.append(_case(boxes, scores, 0.5, 6))
    g = torch.Generator(device="cuda").manual_seed(117)
    # N=1: always kept
    cases.append(_case(torch.tensor([[0., 0., 10., 10.]], device="cuda"),
                       torch.tensor([0.3], device="cuda"), 0.5, 1))
    # all disjoint: everything kept regardless of scores
    N = 8
    b = torch.stack([torch.tensor([float(i * 100), 0., float(i * 100 + 50), 50.])
                     for i in range(N)]).to("cuda")
    s = torch.rand(N, device="cuda", generator=g)
    cases.append(_case(b, s, 0.5, N))
    # all identical: only the top-scored kept
    N = 6
    b = torch.tensor([[10., 10., 30., 30.]]).expand(N, 4).contiguous().to("cuda")
    s = torch.tensor([0.1, 0.9, 0.5, 0.9, 0.2, 0.9], device="cuda")
    cases.append(_case(b, s, 0.5, N))
    # equal scores: tie order = increasing index (stable argsort of -s)
    N = 4
    b = torch.tensor([[0., 0., 10., 10.], [1., 1., 11., 11.],
                      [20., 20., 30., 30.], [2., 2., 12., 12.]], device="cuda")
    s = torch.tensor([0.7, 0.7, 0.7, 0.7], device="cuda")
    cases.append(_case(b, s, 0.5, N))
    # negative coords
    N = 4
    b = torch.tensor([[-100., -100., -50., -50.], [-95., -95., -45., -45.],
                      [10., 10., 60., 60.], [15., 15., 65., 65.]], device="cuda")
    s = torch.tensor([0.8, 0.6, 0.7, 0.5], device="cuda")
    cases.append(_case(b, s, 0.4, N))
    # moderate random with clustered boxes
    N = 256
    centers = torch.rand(N // 4, 2, device="cuda", generator=g) * 800 - 400
    idx = torch.randint(0, N // 4, (N,), device="cuda", generator=g)
    sz = torch.rand(N, 2, device="cuda", generator=g) * 30 + 10
    ctr = centers[idx]
    b = torch.cat([ctr - sz / 2, ctr + sz / 2], dim=1).contiguous()
    s = torch.rand(N, device="cuda", generator=g)
    cases.append(_case(b, s, 0.5, N))
    # iou_threshold = 0: suppress ANY overlap
    N = 3
    b = torch.tensor([[0., 0., 10., 10.], [5., 5., 15., 15.],
                      [20., 20., 30., 30.]], device="cuda")
    s = torch.tensor([0.9, 0.8, 0.7], device="cuda")
    cases.append(_case(b, s, 0.0, N))
    return cases


def check(args):
    boxes, scores, keep, thr, N = args
    want = _reference(boxes, scores, thr, N)
    got = keep
    ok = bool((got == want).all().item()) and not (got == -1).any().item()
    return ok
