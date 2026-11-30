# TurboQuant KV attention (LeetGPU #95, hard) — Triton on the GB10
# (sm_121). The CUDA-harness cell formula, factorized: the key-side
# vectors stay UNROTATED — the rotation is absorbed by projecting
# the query — so
#   scores[b,s] = sum_d codebook[K_idx[s,d]]·QP[b,d]
#               + scale·γ_s·sum_d signs[s,d]·QS[b,d]
# with QP = Q @ Pi and QS = Q @ S_mat ((B, D) each, one small
# row-per-program kernel each), then one score kernel per (b,
# s-tile): gather the codebook values (global-memory gather load),
# fp64 fold over D. fp32 dots (values exact); fp64 accumulation
# matches the reference at 1e-3.
import torch
import triton
import triton.language as tl


@triton.jit
def _qproj_kernel(q_ptr, m_ptr, o_ptr, B, D):
    # o[b, :] = Q[b, :] @ Mat (row-major (D, D)); one program per row
    b = tl.program_id(0)
    k = tl.arange(0, 256)
    km = k < D
    qv = tl.load(q_ptr + b * D + k, mask=km, other=0.0).to(tl.float32)
    dd = tl.arange(0, 256)
    dm = dd < D
    mv = tl.load(m_ptr + k[:, None] * D + dd[None, :],
                 mask=km[:, None] & dm[None, :], other=0.0).to(tl.float32)
    o = tl.sum(qv[:, None] * mv, axis=0)
    tl.store(o_ptr + b * D + dd, o, mask=dm)


@triton.jit
def _score_kernel(qp_ptr, qs_ptr, ki_ptr, sg_ptr, g_ptr, cb_ptr, o_ptr,
                  S, D, scale, BD: tl.constexpr):
    b = tl.program_id(0)
    ps = tl.program_id(1)
    rs = ps * BD + tl.arange(0, BD)
    smask = rs < S
    dd = tl.arange(0, 256)
    dm = dd < D
    qp = tl.load(qp_ptr + b * D + dd, mask=dm, other=0.0).to(tl.float64)
    qs = tl.load(qs_ptr + b * D + dd, mask=dm, other=0.0).to(tl.float64)
    ki = tl.load(ki_ptr + rs[:, None] * D + dd[None, :],
                 mask=smask[:, None] & dm[None, :], other=0).to(tl.int32)
    cbv = tl.load(cb_ptr + ki, mask=smask[:, None] & dm[None, :],
                  other=0.0).to(tl.float64)
    sg = tl.load(sg_ptr + rs[:, None] * D + dd[None, :],
                 mask=smask[:, None] & dm[None, :], other=0.0).to(tl.float64)
    gm = tl.load(g_ptr + rs, mask=smask, other=0.0).to(tl.float64)
    acc = tl.sum(cbv * qp[None, :] +
                 scale * gm[:, None] * sg * qs[None, :], axis=1)
    tl.store(o_ptr + b * S + rs, acc.to(tl.float32), mask=smask)


def solve(Q: torch.Tensor, K_idx: torch.Tensor, qjl_signs: torch.Tensor,
          gamma: torch.Tensor, Pi: torch.Tensor, S_mat: torch.Tensor,
          codebook: torch.Tensor, scores: torch.Tensor, B: int, S: int,
          D: int, C: int):
    scale = float((torch.pi / 2.0) ** 0.5) / D
    QP = torch.empty(B, D, device="cuda", dtype=torch.float32)
    QS = torch.empty(B, D, device="cuda", dtype=torch.float32)
    _qproj_kernel[(B,)](Q, Pi.view(D, D), QP, B, D, num_warps=4)
    _qproj_kernel[(B,)](Q, S_mat.view(D, D), QS, B, D, num_warps=4)
    BN = 32
    _score_kernel[(B, (S + BN - 1) // BN)](
        QP, QS, K_idx.view(S, D), qjl_signs.view(S, D).float(), gamma,
        codebook, scores, S, D, scale, BD=BN, num_warps=4)
