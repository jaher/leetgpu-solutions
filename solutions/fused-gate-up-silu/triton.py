# Fused Gate-Up Projection with SiLU (LeetGPU #146, hard) — Triton.
# One program per (m, i): fp64 dot over H for the gate column i and
# the up column I+i (both columns walked in the same H-tiles — one
# read of x[m, :] per tile serves both dots), then
# output = SiLU(g)·u = g/(1+e^-g)·u in fp64. fp32 I/O.
import torch
import triton
import triton.language as tl


@triton.jit
def _gateup_kernel(x_ptr, w_ptr, o_ptr, H, I, BLOCK_H: tl.constexpr):
    m = tl.program_id(0)
    i = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    accg = tl.zeros((), dtype=tl.float64)
    accu = tl.zeros((), dtype=tl.float64)
    for h0 in range(0, H, BLOCK_H):
        hv = h0 + offs
        hm = hv < H
        xv = tl.load(x_ptr + m * H + hv, mask=hm, other=0.0).to(tl.float64)
        wg = tl.load(w_ptr + hv * (2 * I) + i, mask=hm, other=0.0).to(tl.float64)
        wu = tl.load(w_ptr + hv * (2 * I) + I + i, mask=hm, other=0.0).to(tl.float64)
        accg += tl.sum(xv * wg, axis=0)
        accu += tl.sum(xv * wu, axis=0)
    o = accg / (1.0 + tl.exp(-accg)) * accu
    tl.store(o_ptr + m * I + i, o.to(tl.float32))


def solve(x, W_gate_up, output, M, H, I):
    BLOCK_H = 128
    _gateup_kernel[(M, I)](x, W_gate_up, output, H, I, BLOCK_H)
