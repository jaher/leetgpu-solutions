# Linear attention (LeetGPU #56, hard) — Triton on the GB10
# (sm_121). The associativity trick, three kernels (the CUDA
# design): phi elementwise on Q/K (ELU+1); KV = phiK^T V (d×d, one
# program per column, M streamed in BK chunks, fp64 accumulators —
# M up to 10k-term reductions must match the fp64 reference at
# 2e-3) plus ksum = column sums of phiK in the same program grid;
# then O = phiQ · KV / (phiQ · ksum) — one program per query row,
# den folded in the k-loop, num accumulated per column in fp64,
# divide, store fp32. d <= 128 keeps the row program's O(d^2) work
# register-resident as scalar folds.
import torch
import triton
import triton.language as tl


@triton.jit
def _phi_kernel(q_ptr, k_ptr, qp_ptr, kp_ptr, n):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < n
    q = tl.load(q_ptr + i, mask=m, other=0.0)
    k = tl.load(k_ptr + i, mask=m, other=0.0)
    qp = tl.where(q > 0, q + 1.0, tl.exp(q))
    kp = tl.where(k > 0, k + 1.0, tl.exp(k))
    tl.store(qp_ptr + i, qp, mask=m)
    tl.store(kp_ptr + i, kp, mask=m)


@triton.jit
def _kv_ks_kernel(kp_ptr, v_ptr, kv_ptr, ks_ptr, M, d,
                  BK: tl.constexpr):
    # one program per column c: KV[k, c] for all k, and ksum[c]
    c = tl.program_id(0)
    ks = tl.zeros((), dtype=tl.float64)
    for m0 in range(0, M, BK):
        rm = m0 + tl.arange(0, BK)
        mm = rm < M
        ks += tl.sum(tl.load(kp_ptr + rm * d + c, mask=mm,
                             other=0.0).to(tl.float64), axis=0)
    tl.store(ks_ptr + c, ks.to(tl.float32))
    for k in range(0, d):
        acc = tl.zeros((), dtype=tl.float64)
        for m0 in range(0, M, BK):
            rm = m0 + tl.arange(0, BK)
            mm = rm < M
            kpv = tl.load(kp_ptr + rm * d + k, mask=mm,
                          other=0.0).to(tl.float64)
            vv = tl.load(v_ptr + rm * d + c, mask=mm,
                         other=0.0).to(tl.float64)
            acc += tl.sum(kpv * vv, axis=0)
        tl.store(kv_ptr + k * d + c, acc.to(tl.float32))


@triton.jit
def _out_kernel(qp_ptr, kv_ptr, ks_ptr, o_ptr, M, d):
    m = tl.program_id(0)
    den = tl.zeros((), dtype=tl.float64)
    for k in range(0, d):
        den += tl.load(qp_ptr + m * d + k).to(tl.float64) * tl.load(
            ks_ptr + k).to(tl.float64)
    c = 0
    while c < d:
        s = tl.zeros((), dtype=tl.float64)
        k = 0
        while k < d:
            s += tl.load(qp_ptr + m * d + k).to(tl.float64) * tl.load(
                kv_ptr + k * d + c).to(tl.float64)
            k += 1
        tl.store(o_ptr + m * d + c, (s / den).to(tl.float32))
        c += 1


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, d: int):
    n = M * d
    Qp = torch.empty_like(Q)
    Kp = torch.empty_like(K)
    _phi_kernel[((n + 1023) // 1024,)](Q, K, Qp, Kp, n, num_warps=4)
    KV = torch.empty(d, d, device="cuda", dtype=torch.float32)
    ks = torch.empty(d, device="cuda", dtype=torch.float32)
    _kv_ks_kernel[(d,)](Kp, V, KV, ks, M, d, BK=1024, num_warps=4)
    _out_kernel[(M,)](Qp, KV, ks, output, M, d, num_warps=1)
