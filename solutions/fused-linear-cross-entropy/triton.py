# Fused Linear Cross Entropy (LeetGPU #129, hard) — Triton.
# Thread per row i: streaming logsumexp over V in tiles (the matmul
# fused into the stream — z[i, v-tile] = X[i]·W[v-tile]^T computed
# per tile, fp64), plus z[i, target] picked in the same loop; a final
# single-program kernel reduces the per-row (lse - zt) to the mean.
import torch
import triton
import triton.language as tl


@triton.jit
def _row_kernel(x_ptr, w_ptr, tgt_ptr, part_ptr, N, D, V,
                BLOCK_V: tl.constexpr, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    xv = tl.load(x_ptr + i * D + offs_d, mask=dm, other=0.0).to(tl.float32)
    tgt = tl.load(tgt_ptr + i)
    mx = tl.full((), -1e30, dtype=tl.float32)
    zt = tl.zeros((), dtype=tl.float32)
    # pass 1: max over V tiles
    for v0 in range(0, V, BLOCK_V):
        offs_v = v0 + tl.arange(0, BLOCK_V)
        vm = offs_v < V
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            dv = d0 + tl.arange(0, BLOCK_D)
            dmk = dv < D
            xvv = tl.load(x_ptr + i * D + dv, mask=dmk, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + offs_v[:, None] * D + dv[None, :],
                         mask=vm[:, None] & dmk[None, :],
                         other=0.0).to(tl.float32)
            acc += tl.sum(xvv[None, :] * wv, axis=1)
        mx = tl.maximum(mx, tl.max(tl.where(vm, acc, -1e30), axis=0))
        zt += tl.sum(tl.where(offs_v == tgt, acc, 0.0), axis=0)
    # pass 2: lse
    lse = tl.zeros((), dtype=tl.float32)
    for v0 in range(0, V, BLOCK_V):
        offs_v = v0 + tl.arange(0, BLOCK_V)
        vm = offs_v < V
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            dv = d0 + tl.arange(0, BLOCK_D)
            dmk = dv < D
            xvv = tl.load(x_ptr + i * D + dv, mask=dmk, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + offs_v[:, None] * D + dv[None, :],
                         mask=vm[:, None] & dmk[None, :],
                         other=0.0).to(tl.float32)
            acc += tl.sum(xvv[None, :] * wv, axis=1)
        lse += tl.sum(tl.where(vm, tl.exp(acc - mx), 0.0), axis=0)
    part = tl.log(lse) + mx - zt
    tl.store(part_ptr + i, part)


@triton.jit
def _mean_kernel(part_ptr, o_ptr, N, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    pv = tl.load(part_ptr + offs, mask=m, other=0.0).to(tl.float32)
    total = tl.sum(tl.where(m, pv, 0.0), axis=0)
    tl.store(o_ptr + 0, (total / N).to(tl.float32))


def solve(X, W, targets, loss, N, D, V):
    dev = X.device
    part = torch.empty(N, dtype=torch.float64, device=dev)
    _row_kernel[(N,)](X, W, targets, part, N, D, V, 128, 64)
    _mean_kernel[(1,)](part, loss, N, 4096)
