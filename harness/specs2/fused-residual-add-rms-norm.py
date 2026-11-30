# Phase-2 spec: fused-residual-add-rms-norm (LeetGPU #83, medium).
# z = x + residual; out[i,j] = z[i,j] / sqrt(mean(z_i^2) + eps) * w[j].
# fp32, per-row over C. Reference fp64 (mirrors CUDA harness), tol
# atol=rtol=1e-4. eps=1e-5. Perf N=4096 C=4096 (reduced).
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(3)
    specs = [(1, 1), (1, 4), (2, 4), (4, 4), (4, 8), (16, 64),
             (32, 256), (256, 4096)]
    zero_flags = [False, False, True, False, False, False, False, False]
    for (N, C), zx in zip(specs, zero_flags):
        x = (torch.zeros(N, C, device="cuda") if zx else
             torch.empty(N, C, device="cuda").uniform_(-10, 10, generator=g))
        r = torch.empty(N, C, device="cuda").uniform_(-10, 10, generator=g)
        w = torch.empty(C, device="cuda").uniform_(0.5, 2.0, generator=g)
        out = torch.full((N, C), float("nan"), device="cuda")
        cases.append((x, r, w, out, N, C, 1e-5))
    return cases


def check(args):
    x, r, w, out, N, C, eps = args
    zd = x.double() + r.double()
    s2 = (zd * zd).sum(dim=1, keepdim=True) / C
    inv = 1.0 / torch.sqrt(s2 + eps)
    ref = zd * inv * w.double()
    return torch.allclose(out, ref.float(), atol=1e-4, rtol=1e-4)
