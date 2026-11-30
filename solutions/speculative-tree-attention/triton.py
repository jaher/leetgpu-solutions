# Speculative Tree Attention (LeetGPU #132, hard) — Triton.
# Thread per (i, h): the ancestor chain of node i is walked on device
# (parents[i] < i, -1 terminates) into a chain bitmap + list (T ≤ 128
# so the chain is at most 128 nodes); two passes over the attention
# set — the P context positions then the chain nodes — max first
# (fp64), then z + the V-accumulator; final divide.
import torch
import triton
import triton.language as tl


@triton.jit
def _treeattn_kernel(q_ptr, kc_ptr, vc_ptr, kt_ptr, vt_ptr, par_ptr,
                     o_ptr, T, P, H, D, scale,
                     BLOCK_D: tl.constexpr):
    t = tl.program_id(0)
    i = t % 128
    h = t // 128
    if i < T:
        offs_d = tl.arange(0, BLOCK_D)
        dm = offs_d < D
        q = tl.load(q_ptr + (i * H + h) * D + offs_d, mask=dm,
                    other=0.0).to(tl.float64)
        # walk the ancestor chain into a (128,) membership vector (over
        # tree nodes) + count; chain members are tree-node indices
        mem = tl.zeros((128,), dtype=tl.int32)
        cnt = 0
        p = tl.load(par_ptr + i)
        while p >= 0:
            mem = tl.where(tl.arange(0, 128) == p, 1, mem)
            cnt += 1
            p = tl.load(par_ptr + p)
        mem = tl.where(tl.arange(0, 128) == i, 1, mem)
        cnt += 1
        # pass 1: max over context then chain
        mx = tl.full((), -1e30, dtype=tl.float64)
        for s in range(0, P):
            kv = tl.load(kc_ptr + (s * H + h) * D + offs_d, mask=dm,
                         other=0.0).to(tl.float64)
            sc = tl.sum(q * kv, axis=0) * scale
            if sc > mx:
                mx = sc
        for j in range(0, 128):
            is_mem = tl.sum(tl.where(tl.arange(0, 128) == j, mem, 0), axis=0)
            if is_mem > 0:
                kv = tl.load(kt_ptr + (j * H + h) * D + offs_d, mask=dm,
                             other=0.0).to(tl.float64)
                sc = tl.sum(q * kv, axis=0) * scale
                if sc > mx:
                    mx = sc
        # pass 2: z + acc
        z = tl.zeros((), dtype=tl.float64)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
        for s in range(0, P):
            kv = tl.load(kc_ptr + (s * H + h) * D + offs_d, mask=dm,
                         other=0.0).to(tl.float64)
            sc = tl.sum(q * kv, axis=0) * scale
            w = tl.exp(sc - mx)
            z += w
            vv = tl.load(vc_ptr + (s * H + h) * D + offs_d, mask=dm,
                         other=0.0).to(tl.float64)
            acc += w * vv
        for j in range(0, 128):
            is_mem = tl.sum(tl.where(tl.arange(0, 128) == j, mem, 0), axis=0)
            if is_mem > 0:
                kv = tl.load(kt_ptr + (j * H + h) * D + offs_d, mask=dm,
                             other=0.0).to(tl.float64)
                sc = tl.sum(q * kv, axis=0) * scale
                w = tl.exp(sc - mx)
                z += w
                vv = tl.load(vt_ptr + (j * H + h) * D + offs_d, mask=dm,
                             other=0.0).to(tl.float64)
                acc += w * vv
        tl.store(o_ptr + (i * H + h) * D + offs_d, (acc / z).to(tl.float32),
                 mask=dm)


def solve(Q, K_cache, V_cache, K_tree, V_tree, parents, output,
          T, P, H, D):
    _treeattn_kernel[(128 * H,)](Q, K_cache, V_cache, K_tree, V_tree,
                                 parents, output, T, P, H, D,
                                 1.0 / (D ** 0.5), 256)
