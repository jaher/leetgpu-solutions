# N-body Gravitational Force (LeetGPU #101) — Triton on the GB10
# (sm_121). One program per target body i (grid (N,)): the program
# streams all N sources j in BJ chunks (positions cached in registers
# per chunk, masses broadcast), accumulating fx/fy/fz in fp32 scalars;
# r^2 + eps^2, denom = d2*sqrt(d2), the j==i term is zero naturally.
# Scalar-accumulator design: O(N) loads per program, N programs —
# O(N^2) total, fine at the perf size N=8192 (67M interactions).
import torch
import triton
import triton.language as tl


@triton.jit
def _nbody_kernel(p_ptr, m_ptr, f_ptr, N, eps2,
                  BJ: tl.constexpr):
    i = tl.program_id(0)
    rj = tl.arange(0, BJ)
    xi = tl.load(p_ptr + i * 3 + 0)
    yi = tl.load(p_ptr + i * 3 + 1)
    zi = tl.load(p_ptr + i * 3 + 2)
    fx = tl.zeros((), dtype=tl.float32)
    fy = tl.zeros((), dtype=tl.float32)
    fz = tl.zeros((), dtype=tl.float32)
    for j0 in range(0, N, BJ):
        jj = j0 + rj
        jm = jj < N
        xj = tl.load(p_ptr + jj * 3 + 0, mask=jm, other=0.0)
        yj = tl.load(p_ptr + jj * 3 + 1, mask=jm, other=0.0)
        zj = tl.load(p_ptr + jj * 3 + 2, mask=jm, other=0.0)
        mj = tl.load(m_ptr + jj, mask=jm, other=0.0)
        rx = xj - xi
        ry = yj - yi
        rz = zj - zi
        d2 = rx * rx + ry * ry + rz * rz + eps2
        denom = d2 * tl.sqrt(d2)
        w = mj / denom
        fx += tl.sum(tl.where(jm, w * rx, 0.0), axis=0)
        fy += tl.sum(tl.where(jm, w * ry, 0.0), axis=0)
        fz += tl.sum(tl.where(jm, w * rz, 0.0), axis=0)
    tl.store(f_ptr + i * 3 + 0, fx)
    tl.store(f_ptr + i * 3 + 1, fy)
    tl.store(f_ptr + i * 3 + 2, fz)


def solve(positions: torch.Tensor, masses: torch.Tensor,
          forces: torch.Tensor, N: int):
    BJ = 1024
    _nbody_kernel[(N,)](positions, masses, forces, N, 1e-6, BJ=BJ,
                        num_warps=8)
