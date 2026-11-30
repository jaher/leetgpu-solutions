# Multi-Agent Simulation (LeetGPU #14, hard) — Triton on the GB10
# (sm_121). One program per agent i: a scalar-loop walk over all N
# agents accumulating sx/sy/cnt of neighbors with dist < 5.0 (STRICT;
# j == i excluded by the dx+dy==0 test), then the cohesion update.
# This is the N-body #101 thread-per-agent pattern — a tile-matrix
# design would re-load positions N times anyway and the accumulators
# are scalars, so branch divergence on the radius test costs nothing.
# fp64 accumulation, runtime N promoted with N * 1.0.
import torch
import triton
import triton.language as tl


@triton.jit
def _sim_kernel(agents_ptr, out_ptr, N):
    i = tl.program_id(0)
    xi = tl.load(agents_ptr + 4 * i + 0).to(tl.float64)
    yi = tl.load(agents_ptr + 4 * i + 1).to(tl.float64)
    vxi = tl.load(agents_ptr + 4 * i + 2).to(tl.float64)
    vyi = tl.load(agents_ptr + 4 * i + 3).to(tl.float64)
    sx = tl.zeros((), dtype=tl.float64)
    sy = tl.zeros((), dtype=tl.float64)
    cnt = tl.zeros((), dtype=tl.float64)
    for j in range(0, N):
        xj = tl.load(agents_ptr + 4 * j + 0).to(tl.float64)
        yj = tl.load(agents_ptr + 4 * j + 1).to(tl.float64)
        dx = xi - xj
        dy = yi - yj
        # strict radius; j == i is excluded since dx + dy == 0 < 5
        if dx * dx + dy * dy < 25.0 and not (dx == 0.0 and dy == 0.0):
            sx += tl.load(agents_ptr + 4 * j + 2).to(tl.float64)
            sy += tl.load(agents_ptr + 4 * j + 3).to(tl.float64)
            cnt += 1.0
    if cnt > 0.0:
        avx = sx / cnt
        avy = sy / cnt
    else:
        avx = vxi
        avy = vyi
    nvx = vxi + 0.05 * (avx - vxi)
    nvy = vyi + 0.05 * (avy - vyi)
    tl.store(out_ptr + 4 * i + 0, (xi + nvx).to(tl.float32))
    tl.store(out_ptr + 4 * i + 1, (yi + nvy).to(tl.float32))
    tl.store(out_ptr + 4 * i + 2, nvx.to(tl.float32))
    tl.store(out_ptr + 4 * i + 3, nvy.to(tl.float32))


def solve(agents: torch.Tensor, agents_next: torch.Tensor,
          n: int):
    _sim_kernel[(n,)](agents, agents_next, n, num_warps=1)
