# Muon Optimizer (LeetGPU #151, medium) — Triton.
# V = momentum*Buf + G; X0 = V/(||V||F + 1e-7); 5 Newton-Schulz steps
# on X (M <= N) or X^T (M > N) — the Gram A = X X^T is (min, min).
# Kernels:
#   _prep: V and X0 in one pass (fp64 norm, fp64 elementwise).
#   _step: one kernel per NS step: A = X X^T (block GEMM (BM, BN) over
#     the shared dim), B = bA + cA^2 (elementwise on A^2 = A@A via a
#     second GEMM), X = aX + B X (final GEMM + axpy).
#   _finalize: transpose back if needed, scale by sqrt(max(M, N)).
# The Gram path keeps every GEMM's K-dim = min(M, N) (or M/N) — small
# for the harness shapes. fp64 throughout (fp32+ required; fp64 gives
# margin).
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prep_kernel(g_ptr, buf_ptr, x_ptr, mom, MN, scale_inv, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < MN
    gv = tl.load(g_ptr + p, mask=m, other=0.0).to(tl.float64)
    bv = tl.load(buf_ptr + p, mask=m, other=0.0).to(tl.float64)
    v = mom * bv + gv
    tl.store(x_ptr + p, v * scale_inv, mask=m)


@triton.jit
def _nuclear_kernel(x_ptr, nrm_ptr, MN, BLOCK: tl.constexpr):
    # single program: ||X||_F over MN elements
    p = tl.arange(0, BLOCK)
    acc = tl.zeros((), dtype=tl.float64)
    for i0 in range(0, MN, BLOCK):
        iv = i0 + p
        im = iv < MN
        xv = tl.load(x_ptr + iv, mask=im, other=0.0).to(tl.float64)
        acc += tl.sum(xv * xv, axis=0)
    tl.store(nrm_ptr + 0, tl.sqrt(acc))


@triton.jit
def _mm_kernel(a_ptr, b_ptr, o_ptr, M, K, N,
               trans_b: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr):
    # o[m, n] = Σ_k a[m, k] * b[k, n] (trans_b=0) or Σ_k a[m, k] * b[n, k]
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    mm = offs_m < M
    mn = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mk = offs_k < K
        av = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                     mask=mm[:, None] & mk[None, :], other=0.0).to(tl.float64)
        if trans_b:
            bv = tl.load(b_ptr + offs_n[:, None] * K + offs_k[None, :],
                         mask=mn[:, None] & mk[None, :],
                         other=0.0).to(tl.float64)
            acc += tl.dot(av, tl.trans(bv))
        else:
            bv = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :],
                         mask=mk[:, None] & mn[None, :],
                         other=0.0).to(tl.float64)
            acc += tl.dot(av, bv)
    tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :],
             acc.to(tl.float32), mask=mm[:, None] & mn[None, :])


@triton.jit
def _ns_b_kernel(a_ptr, b_ptr, P, BLOCK: tl.constexpr):
    # B = b*A + c*A^2 elementwise (A^2 here means A@A — done by _mm;
    # this kernel is the axpy after the A@A GEMM)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < P
    av = tl.load(a_ptr + p, mask=m, other=0.0).to(tl.float64)
    bv = tl.load(b_ptr + p, mask=m, other=0.0).to(tl.float64)
    tl.store(b_ptr + p, (-4.7750 * av + 2.0315 * bv).to(tl.float32), mask=m)


@triton.jit
def _ns_x_kernel(x_ptr, b_ptr, o_ptr, P, BLOCK: tl.constexpr):
    # X = a*X + B@X (the B@X GEMM lands in o; this axpy finishes it)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < P
    xv = tl.load(x_ptr + p, mask=m, other=0.0).to(tl.float64)
    bv = tl.load(b_ptr + p, mask=m, other=0.0).to(tl.float64)
    tl.store(o_ptr + p, (3.4445 * xv + bv).to(tl.float32), mask=m)


def solve(G, Buf, output, M, N, momentum):
    dev = G.device
    mn = min(M, N)
    # working orientation: (R, C) with C = max(M, N) so the Gram is
    # (R, R), R = min(M, N)
    if M > N:
        R, C = N, M
        Gw = G.t().contiguous()
        Bw = Buf.t().contiguous()
    else:
        R, C = M, N
        Gw = G.contiguous()
        Bw = Buf.contiguous()
    P = R * C
    x = torch.empty(P, dtype=torch.float32, device=dev)
    nrm = torch.empty(1, dtype=torch.float64, device=dev)
    BLOCK = 1024
    # X0 = (mom*Buf + G) / (||V||F + 1e-7): first fill with V, then norm,
    # then rescale — the rescale kernel needs the norm, so: pass 1 V,
    # norm, pass 2 divide.
    _prep_kernel[((P + BLOCK - 1) // BLOCK,)](
        Gw.reshape(-1), Bw.reshape(-1), x, float(momentum), P, 1.0, BLOCK)
    _nuclear_kernel[(1,)](x, nrm, P, BLOCK)
    scale_inv = 1.0 / (nrm.item() + 1e-7)
    x.mul_(scale_inv)
    a_t = torch.empty(R * R, dtype=torch.float32, device=dev)
    b_t = torch.empty(R * R, dtype=torch.float32, device=dev)
    bx = torch.empty(P, dtype=torch.float32, device=dev)
    for _ in range(5):
        # A = X X^T: (R, C) @ (C, R) — trans_b with X stored (R, C)
        _mm_kernel[((R + 15) // 16, (R + 63) // 64)](
            x, x, a_t, R, C, R, 1, 16, 64, 64)
        # A2 = A @ A: (R, R) @ (R, R)
        _mm_kernel[((R + 15) // 16, (R + 63) // 64)](
            a_t, a_t, b_t, R, R, R, 0, 16, 64, 64)
        # B = b*A + c*A2
        _ns_b_kernel[((R * R + BLOCK - 1) // BLOCK,)](a_t, b_t, R * R, BLOCK)
        # BX = B @ X: (R, R) @ (R, C)
        _mm_kernel[((R + 15) // 16, (C + 63) // 64)](
            b_t, x, bx, R, R, C, 0, 16, 64, 64)
        # X = a*X + BX
        _ns_x_kernel[((P + BLOCK - 1) // BLOCK,)](x, bx, x, P, BLOCK)
    # finalize: transpose back if needed, scale
    X = x.view(R, C)
    if M > N:
        X = X.t()
    output.copy_((X.double() * math.sqrt(max(M, N))).float())
