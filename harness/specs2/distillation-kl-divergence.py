# Phase-2 spec: distillation-kl-divergence (LeetGPU #150, medium).
# Forward KL(teacher || student) per row with temperature softening:
#   a = tl/T, b = sl/T; p = softmax(a), q = softmax(b)
#   kl_i = Σ_j p_ij (log p_ij − log q_ij) = Σ p·a − Σ p·b −
#          (logsumexp(a) ... actually kl = Σ p(a − b) + logZq − logZp)
# computed via the stable identity: kl = Σ p*(a-b) - (Zq_shift... use
# direct log-sum-exp formulation in fp64:
#   log p = a - LSE(a); log q = b - LSE(b); kl = Σ p*(log p - log q)
# logits in [-500, 500] → T-scaled still large → shift by row max.
# fp64 reference, tol 1e-3. Cases: both statement examples
# (hand-checked), N=1 V=1 (kl=0), identical distributions (kl=0),
# extreme logits (±500), T=0.5 and 10, moderate perf-like shape.
import torch


def _reference(teacher, student, T, N, V):
    a = teacher.double() / T
    b = student.double() / T
    amax = a.max(dim=1, keepdim=True).values
    bmax = b.max(dim=1, keepdim=True).values
    lse_a = torch.log(torch.exp(a - amax).sum(dim=1)) + amax[:, 0]
    lse_b = torch.log(torch.exp(b - bmax).sum(dim=1)) + bmax[:, 0]
    log_p = a - lse_a[:, None]
    log_q = b - lse_b[:, None]
    p = torch.exp(log_p)
    kl = (p * (log_p - log_q)).sum(dim=1)
    return kl


def _case(teacher, student, kl, T, N, V):
    return (teacher, student, kl, float(T), N, V)


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(150)
    # statement example 1 (T=1)
    tl_ = torch.tensor([[1., 2., 3.], [0., 0., 0.]], device="cuda")
    sl = torch.tensor([[3., 2., 1.], [0., 0., 0.]], device="cuda")
    kl = torch.full((2,), 777.0, device="cuda")
    cases.append(_case(tl_, sl, kl, 1.0, 2, 3))
    # statement example 2 (T=2)
    kl = torch.full((2,), 777.0, device="cuda")
    cases.append(_case(tl_, sl, kl, 2.0, 2, 3))
    # N=1 V=1: p=q=1, kl=0
    cases.append(_case(torch.zeros(1, 1, device="cuda"),
                       torch.zeros(1, 1, device="cuda"),
                       torch.full((1,), 777.0, device="cuda"), 1.0, 1, 1))
    # identical distributions: kl = 0
    N, V = 4, 16
    x = torch.randn(N, V, device="cuda", generator=g) * 3
    cases.append(_case(x, x.clone(), torch.full((N,), 777.0, device="cuda"),
                       2.0, N, V))
    # extreme logits ±500 (T=1)
    x = torch.tensor([[-500., 500., 0.], [500., -500., 0.]], device="cuda")
    y = torch.tensor([[500., -500., 0.], [-500., 500., 0.]], device="cuda")
    cases.append(_case(x, y, torch.full((2,), 777.0, device="cuda"),
                       1.0, 2, 3))
    # T=0.5 and T=10
    N, V = 8, 32
    x = torch.randn(N, V, device="cuda", generator=g) * 50
    y = torch.randn(N, V, device="cuda", generator=g) * 50
    cases.append(_case(x, y, torch.full((N,), 777.0, device="cuda"),
                       0.5, N, V))
    cases.append(_case(x, y, torch.full((N,), 777.0, device="cuda"),
                       10.0, N, V))
    # moderate perf-like
    N, V = 64, 512
    x = torch.randn(N, V, device="cuda", generator=g) * 20
    y = torch.randn(N, V, device="cuda", generator=g) * 20
    cases.append(_case(x, y, torch.full((N,), 777.0, device="cuda"),
                       2.0, N, V))
    return cases


def check(args):
    teacher, student, kl, T, N, V = args
    want = _reference(teacher, student, T, N, V)
    got = kl.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
