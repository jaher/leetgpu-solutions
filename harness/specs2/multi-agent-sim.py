# Phase-2 spec: multi-agent-sim (LeetGPU #14, hard).
# Boids flocking step: neighbors j != i with dist < 5.0 (STRICT);
# v_avg = mean(v_j) or v_i if none; v_new = v + 0.05*(v_avg - v);
# p_new = p + v_new. fp32, fp64 ref, tol atol=rtol=1e-4. Cases mirror
# the CUDA spec: r=5.0 boundary (NOT neighbors), single agent, dense
# cluster, mixed, moderate, perf 10000.
import torch


def _reference(agents, N):
    out = torch.zeros(N, 4, dtype=torch.float64, device="cuda")
    a = agents.double()
    for i in range(N):
        x, y, vx, vy = a[i]
        d = torch.sqrt((a[:, 0] - x) ** 2 + (a[:, 1] - y) ** 2)
        nb = (d < 5.0)
        nb[i] = False
        cnt = int(nb.sum())
        if cnt > 0:
            avx = a[nb, 2].mean()
            avy = a[nb, 3].mean()
        else:
            avx, avy = vx, vy
        nvx = vx + 0.05 * (avx - vx)
        nvy = vy + 0.05 * (avy - vy)
        out[i, 0] = x + nvx
        out[i, 1] = y + nvy
        out[i, 2] = nvx
        out[i, 3] = nvy
    return out


def cases():
    cases = []
    # statement example: exactly r=5.0 apart (boundary, NOT neighbors)
    ag = torch.tensor([[0., 0., 1., 0.], [3., 4., 0., -1.]], device="cuda")
    out = torch.full((2, 4), 777.0, device="cuda")
    cases.append((ag, out, 2))
    # in-radius pair
    ag = torch.tensor([[0., 0., 1., 0.], [1., 0., 2., 1.]], device="cuda")
    out = torch.full((2, 4), 777.0, device="cuda")
    cases.append((ag, out, 2))
    # single agent
    ag = torch.tensor([[5.0, -3.0, 0.5, 0.25]], device="cuda")
    out = torch.full((1, 4), 777.0, device="cuda")
    cases.append((ag, out, 1))
    g = torch.Generator(device="cuda").manual_seed(14)
    # dense cluster at origin
    pos = torch.empty(64, 2, device="cuda").uniform_(-1, 1, generator=g)
    vel = torch.empty(64, 2, device="cuda").uniform_(-2, 2, generator=g)
    ag = torch.cat([pos, vel], dim=1)
    out = torch.full((64, 4), 777.0, device="cuda")
    cases.append((ag, out, 64))
    # mixed: half clustered, half far
    pos1 = torch.empty(64, 2, device="cuda").uniform_(-1, 1, generator=g)
    pos2 = torch.empty(64, 2, device="cuda").uniform_(50, 60, generator=g)
    vel = torch.empty(128, 2, device="cuda").uniform_(-2, 2, generator=g)
    ag = torch.cat([torch.cat([pos1, pos2]), vel], dim=1)
    out = torch.full((128, 4), 777.0, device="cuda")
    cases.append((ag, out, 128))
    for N in [1000, 4096]:
        pos = torch.empty(N, 2, device="cuda").uniform_(-20, 20, generator=g)
        vel = torch.empty(N, 2, device="cuda").uniform_(-2, 2, generator=g)
        ag = torch.cat([pos, vel], dim=1)
        out = torch.full((N, 4), 777.0, device="cuda")
        cases.append((ag, out, N))
    return cases


def check(args):
    agents, out, N = args
    ref = _reference(agents, N)
    return torch.allclose(out, ref.float(), atol=1e-4, rtol=1e-4)
