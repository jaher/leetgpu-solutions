# Phase-2 spec: n-body-force (LeetGPU #101, medium).
# F_i = sum_{j != i} m_j * (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^{3/2},
# eps = 1e-3. The j == i term contributes zero vector naturally
# (r diff = 0). fp32 in/out; reference fp64 (mirrors CUDA harness),
# tol atol=rtol=1e-2. Cases: the CUDA spec's handmade + random sizes.
import torch


def _reference(pos, m, N):
    eps = 1e-3
    out = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    pd = pos.double()
    md = m.double()
    for i in range(N):
        r = pd - pd[i]                       # (N, 3)
        d2 = (r * r).sum(-1) + eps * eps
        denom = d2 * torch.sqrt(d2)
        out[i] = (md[:, None] * r / denom[:, None]).sum(0)
    return out


def cases():
    cases = []
    handmade = [
        (1, [1.0, 2.0, 3.0], [1.5]),
        (2, [-3.0, 0, 0, 0, 0, 0], [1.0, 2.0]),
        (3, [-1, 2, 0.5, 0, 0, 0, 2.5, -1.5, 1], [3, 0.5, 2]),
        (4, [0.0] * 12, [1, 2, 3, 4]),
        (2, [0.0, 0.0, 0.0, 0.0, 3.0, 4.0], [2.0, 1.0]),   # statement
    ]
    for N, p, m in handmade:
        pos = torch.tensor(p, device="cuda").reshape(N, 3)
        mass = torch.tensor(m, device="cuda")
        f = torch.full((N, 3), 777.0, device="cuda")
        cases.append((pos, mass, f, N))
    g = torch.Generator(device="cuda").manual_seed(101)
    for N in [16, 256, 30, 100, 255, 1024]:
        pos = torch.empty(N, 3, device="cuda").uniform_(-5, 5, generator=g)
        mass = torch.empty(N, device="cuda").uniform_(0.5, 2.0, generator=g)
        f = torch.full((N, 3), 777.0, device="cuda")
        cases.append((pos, mass, f, N))
    return cases


def check(args):
    pos, mass, f, N = args
    ref = _reference(pos, mass, N)
    return torch.allclose(f, ref.float(), atol=1e-2, rtol=1e-2)
