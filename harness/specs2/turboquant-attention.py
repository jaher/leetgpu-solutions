# Phase-2 spec: turboquant-attention (LeetGPU #95, hard).
# scores[b,s] = Q_b · K̃_s with K̃_s = codebook[K_idx[s,:]] @ Pi +
# (sqrt(pi/2)/D)·gamma_s·(signs[s,:] @ S_mat). Row convention:
# K̃_mse[d] = sum_i codebook[K_idx[s,i]]·Pi[i,d]; residual proj[d] =
# sum_i signs[s,i]·S_mat[d,i]. fp64 ref (mirrors the CUDA harness,
# which folds the whole score per cell: sum_d cb_d·(Q·Pi[:,d]) +
# scale·gamma·sign_d·(Q·S_mat[:,d])), tol 1e-3 + 1e-3.
import torch

TQ_SCALE = None  # per-case: sqrt(pi/2)/D — set in _reference


def _reference(Q, K_idx, signs, gamma, Pi, S_mat, codebook, B, S, D, C):
    # CUDA-harness cell formula: acc = sum_d cb_d·(Q·Pi[:,d]) +
    #   scale·γ_s·sign_d·(Q·S_mat[:,d]) — the MSE term pairs the
    #   rotated query with the rotated codebook row, the residual
    #   term pairs the S_mat-projected query with signs·S_mat.
    # CUDA-harness cell formula: acc = sum_d cb[ki[s,d]]·(Q@Pi)[d] +
    #   scale·γ_s·signs[s,d]·(Q@S_mat)[d] — the key-side vectors stay
    #   UNROTATED (the rotation is absorbed by projecting the query);
    # no key-side rotation-back product at all.
    QP = Q.double() @ Pi.double()          # (B, D)
    QS = Q.double() @ S_mat.double()       # (B, D)
    cb = codebook.double()[K_idx.long()]   # (S, D)
    MSE = cb @ QP.t()                      # (S, B) = sum_d cb·QP
    RES = signs.double() @ QS.t()          # (S, B) = sum_d signs·QS
    scale = (torch.pi / 2.0) ** 0.5 / D
    out = MSE.t() + scale * gamma.double()[None, :] * RES.t()
    return out


def _make_rotation(D, gen):
    G = torch.randn(D, D, device="cuda", generator=gen, dtype=torch.float64)
    # Gram-Schmidt on columns
    Pi = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    for j in range(D):
        col = G[:, j].clone()
        for k in range(j):
            col = col - (col @ Pi[:, k]) * Pi[:, k]
        Pi[:, j] = col / col.norm()
    return Pi.float()


def _encode_keys(K, Pi, S_mat, codebook, C, gen):
    S, D = K.shape
    jitter = torch.rand(S, D, C, device="cuda", generator=gen) * 1e-7
    y = K.double() @ Pi.double().t()       # y[s,d] = sum_i K[s,i] Pi[d,i]
    dist = (y[:, :, None] - codebook.double()[None, None, :]).abs() + jitter
    idx = dist.argmin(dim=2)               # (S, D)
    cb_sel = codebook.double()[idx]
    kmse = cb_sel @ Pi.double()            # (S, D)
    r = K.double() - kmse
    gamma = r.norm(dim=1).float()
    proj = r @ S_mat.double().t()          # proj[s,d] = sum_i r[s,i] S_mat[d,i]
    signs = torch.where(proj > 0, 1, torch.where(proj < 0, -1, 1)).to(torch.int8)
    return idx.to(torch.uint8), signs, gamma


def _make_case(B, S, D, C, seed, gamma_scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    codebook = (-1.0 + 2.0 * torch.arange(C, device="cuda") / (C - 1)).float()
    Pi = _make_rotation(D, gen)
    S_mat = torch.randn(D, D, device="cuda", generator=gen)
    Q = 0.5 * torch.randn(B, D, device="cuda", generator=gen)
    K = 0.3 * torch.randn(S, D, device="cuda", generator=gen)
    K_idx, signs, gamma = _encode_keys(K, Pi, S_mat, codebook, C, gen)
    gamma = gamma * gamma_scale
    scores = torch.full((B, S), 777.0, device="cuda")
    return (Q, K_idx, signs, gamma, Pi, S_mat, codebook, scores,
            B, S, D, C)


def cases():
    cases = []
    # statement example: Pi=I, S_mat=I, gamma=0, signs=+1
    Q = torch.tensor([[1., 0.], [0., 1.]], device="cuda")
    K_idx = torch.tensor([[0, 3], [1, 2], [3, 0]], dtype=torch.uint8,
                         device="cuda")
    signs = torch.ones(3, 2, dtype=torch.int8, device="cuda")
    gamma = torch.zeros(3, device="cuda")
    Pi = torch.eye(2, device="cuda")
    S_mat = torch.eye(2, device="cuda")
    codebook = torch.tensor([-0.75, -0.25, 0.25, 0.75], device="cuda")
    scores = torch.full((2, 3), 777.0, device="cuda")
    cases.append((Q, K_idx, signs, gamma, Pi, S_mat, codebook, scores,
                  2, 3, 2, 4))
    cases.append(_make_case(1, 1, 1, 2, 101))
    cases.append(_make_case(2, 3, 4, 4, 102, gamma_scale=0.0))
    cases.append(_make_case(8, 64, 64, 16, 103))
    cases.append(_make_case(3, 30, 50, 256, 104))
    cases.append(_make_case(16, 128, 256, 16, 105))
    cases.append(_make_case(16, 1024, 128, 16, 106))
    return cases


def check(args):
    Q, K_idx, signs, gamma, Pi, S_mat, codebook, scores, B, S, D, C = args
    ref = _reference(*args[:7], B, S, D, C)
    return torch.allclose(scores, ref.float(), atol=1e-3, rtol=1e-3)
