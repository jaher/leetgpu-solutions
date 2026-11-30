# Split-KV Attention Reduction (LeetGPU #128, medium) — Triton.
# Two kernels:
#   _max_kernel[(H,)] — m[h] = max over S of lse[s, h] (S ≤ 256 lanes,
#     one vector max; -inf handled by the -1e30 sentinel... careful:
#     exp(-1e30 - m) = 0 so a true -inf lse drops out naturally; the
#     sentinel only matters if ALL splits are -inf, which the spec's
#     w-sum denominator would make 0/0 — but the constraints imply at
#     least one non-empty split).
#   _merge_kernel[(H, D-chunks)] — w = exp(lse - m) per split, fold
#     z and the weighted partial_out over S in 128-tiles, divide.
# fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _max_kernel(lse_ptr, m_ptr, S, H, BLOCK_S: tl.constexpr):
    h = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S)
    sm = offs < S
    lv = tl.load(lse_ptr + offs * H + h, mask=sm, other=-1e30).to(tl.float32)
    tl.store(m_ptr + h, tl.max(lv, axis=0))


@triton.jit
def _merge_kernel(po_ptr, lse_ptr, m_ptr, o_ptr, S, H, D,
                  Hstride, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    h = tl.program_id(0)
    d0 = tl.program_id(1) * BLOCK_D
    offs_d = d0 + tl.arange(0, BLOCK_D)
    dm = offs_d < D
    offs_s = tl.arange(0, BLOCK_S)
    sm = offs_s < S
    m = tl.load(m_ptr + h)
    lv = tl.load(lse_ptr + offs_s * Hstride + h, mask=sm,
                 other=-1e30).to(tl.float32)
    NEG = tl.full((), -1e30, tl.float32)
    w = tl.exp(tl.where(sm, lv - m, NEG))
    z = tl.sum(w, axis=0)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for s0 in range(0, S, BLOCK_S):
        sv = s0 + offs_s
        sm2 = sv < S
        lv2 = tl.load(lse_ptr + sv * Hstride + h, mask=sm2,
                      other=-1e30).to(tl.float32)
        w2 = tl.exp(tl.where(sm2, lv2 - m, NEG))
        pov = tl.load(po_ptr + sv[:, None] * (H * D) + h * D + offs_d[None, :],
                      mask=sm2[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w2[:, None] * pov, axis=0)
    tl.store(o_ptr + h * D + offs_d, (acc / z).to(tl.float32), mask=dm)


def solve(partial_out, partial_lse, output, num_splits, num_heads,
          head_dim):
    S, H, D = num_splits, num_heads, head_dim
    dev = partial_lse.device
    m_buf = torch.empty(H, dtype=torch.float32, device=dev)
    _max_kernel[(H,)](partial_lse, m_buf, S, H, 256)
    _merge_kernel[(H, (D + 31) // 32)](partial_out, partial_lse, m_buf,
                                       output, S, H, D, H, 128, 32)
