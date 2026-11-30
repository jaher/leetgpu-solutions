# Connected components (LeetGPU #79) — Triton on the GB10 (sm_121).
# Shiloach-Vishkin style hooking + pointer jumping, the CUDA winner's
# scheme in Triton:
#   1. _hook_kernel: one program per edge block; pu = parent[u],
#      pv = parent[v]; the smaller root atomically hooks the larger
#      (tl.atomic_min on parent[larger_root]).
#   2. _compress_kernel: one program per vertex block;
#      parent[v] = parent[parent[v]] (one level per call).
#   3. changed-flag via a per-block any-reduce + host fold; iterate
#      until a full round changes nothing. At fixpoint parent[v] is the
#      component's minimum vertex ID.
import torch
import triton
import triton.language as tl


@triton.jit
def _hook_kernel(src_ptr, dst_ptr, parent_ptr, changed_ptr, m, M_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * M_BLOCK + tl.arange(0, M_BLOCK)
    mask = e < m
    u = tl.load(src_ptr + e, mask=mask, other=0)
    v = tl.load(dst_ptr + e, mask=mask, other=0)
    pu = tl.load(parent_ptr + u, mask=mask, other=0)
    pv = tl.load(parent_ptr + v, mask=mask, other=0)
    changed = tl.zeros((M_BLOCK,), dtype=tl.int32)
    # hook larger root to smaller (atomicMin)
    c1 = pu < pv
    tl.atomic_min(parent_ptr + pv, pu, mask=mask & c1)
    c2 = pv < pu
    tl.atomic_min(parent_ptr + pu, pv, mask=mask & c2)
    changed = tl.where(c1 | c2, 1, 0)
    tl.atomic_max(changed_ptr + pid, tl.max(changed))


@triton.jit
def _compress_kernel(parent_ptr, n, N_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    v = pid * N_BLOCK + tl.arange(0, N_BLOCK)
    mask = v < n
    p = tl.load(parent_ptr + v, mask=mask, other=0)
    pp = tl.load(parent_ptr + p, mask=mask, other=0)
    tl.store(parent_ptr + v, pp, mask=mask)


def solve(src: torch.Tensor, dst: torch.Tensor, labels: torch.Tensor,
          n: int, m: int):
    dev = labels.device
    labels.copy_(torch.arange(n, device=dev, dtype=torch.int32))
    M_BLOCK = 1024
    N_BLOCK = 1024
    mb = (m + M_BLOCK - 1) // M_BLOCK
    nb = (n + N_BLOCK - 1) // N_BLOCK
    changed = torch.zeros(mb, device=dev, dtype=torch.int32)
    while True:
        changed.zero_()
        _hook_kernel[(mb,)](src, dst, labels, changed, m, M_BLOCK=M_BLOCK,
                            num_warps=4)
        _compress_kernel[(nb,)](labels, n, N_BLOCK=N_BLOCK, num_warps=4)
        if int(changed.max().item()) == 0:
            break
    # final full compression to roots
    while True:
        p = labels.long()
        pp = labels[p].long()
        if bool(torch.equal(pp.int(), labels)):
            break
        labels.copy_(pp.int())
