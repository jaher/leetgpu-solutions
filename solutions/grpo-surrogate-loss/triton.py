# GRPO Surrogate Loss (LeetGPU #109) — Triton on the GB10 (sm_121).
# Kernel 1: per-prompt group stats — one program per prompt b computes
# mu_b and population sigma_b over G rewards, writes A[b, :G].
# Kernel 2: two-level fp64 partial reduction over the flattened B*G*S
# tokens (per-chunk tl.sum partials, then an fp64 fold writing
# output[0] = -mean(L - beta*K)) — the ppo #107 template.
import torch
import triton
import triton.language as tl


@triton.jit
def _adv_kernel(r_ptr, a_ptr, G, BG: tl.constexpr):
    b = tl.program_id(0)
    rg = tl.arange(0, BG)
    gm = rg < G
    R = tl.load(r_ptr + b * G + rg, mask=gm, other=0.0).to(tl.float64)
    mu = tl.sum(R, axis=0) / G
    var = tl.sum(tl.where(gm, (R - mu) * (R - mu), 0.0), axis=0) / G
    sigma = tl.sqrt(var)
    A = tl.where(gm, (R - mu) / (sigma + 1e-8), 0.0)
    tl.store(a_ptr + b * G + rg, A, mask=gm)


@triton.jit
def _partial_kernel(a_ptr, lp_ptr, lpo_ptr, lref_ptr, part_ptr,
                    N, S, eps, beta, BLK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLK + tl.arange(0, BLK)
    m = r < N
    a = tl.load(a_ptr + r // S, mask=m, other=0.0)
    lp = tl.load(lp_ptr + r, mask=m, other=0.0)
    lpo = tl.load(lpo_ptr + r, mask=m, other=0.0)
    lref = tl.load(lref_ptr + r, mask=m, other=0.0)
    ratio = tl.exp(lp - lpo)
    rc = tl.minimum(1.0 + eps, tl.maximum(1.0 - eps, ratio))
    L = tl.minimum(ratio * a, rc * a)
    d = lref - lp
    K = tl.exp(d) - d - 1.0
    term = L - beta * K
    term = tl.where(m, term, 0.0)   # masked lanes: zero AFTER the math
    tl.store(part_ptr + pid, tl.sum(term.to(tl.float64), axis=0))


@triton.jit
def _fold_kernel(part_ptr, out_ptr, NP, N, NB: tl.constexpr):
    rp = tl.arange(0, NB)
    pm = rp < NP
    parts = tl.load(part_ptr + rp, mask=pm, other=0.0)
    tl.store(out_ptr, -tl.sum(parts, axis=0) / (N * 1.0))


def solve(rewards: torch.Tensor, log_pi: torch.Tensor,
          log_pi_old: torch.Tensor, log_ref: torch.Tensor,
          output: torch.Tensor, clip_eps: float, beta: float,
          B: int, G: int, S: int):
    A = torch.empty(B, G, device="cuda", dtype=torch.float64)
    _adv_kernel[(B,)](rewards.view(-1), A.view(-1), G,
                      BG=max(32, 1 << (G - 1).bit_length()), num_warps=4)
    N = B * G * S
    BLK = 4096
    NP = (N + BLK - 1) // BLK
    parts = torch.empty(NP, device="cuda", dtype=torch.float64)
    _partial_kernel[(NP,)](A.view(-1), log_pi.view(-1), log_pi_old.view(-1),
                           log_ref.view(-1), parts, N, S, clip_eps, beta,
                           BLK=BLK, num_warps=8)
    NB = max(1024, 1 << (NP - 1).bit_length())
    _fold_kernel[(1,)](parts, output, NP, N, NB=NB, num_warps=8)
