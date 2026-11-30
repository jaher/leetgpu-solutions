# Paged Chunked Prefill Attention (LeetGPU #145, hard) — Triton.
# Mixed batch (decodes + prefill chunks) over a paged KV cache, GQA.
# Thread per (query token i, head h): locate seq s via cu_seqlens_q,
# position p = L - n + (i - lo); two passes over the causal prefix
# 0..p walking the paged cache through block_table[s, t // bs] (max,
# then z + V-accumulator), fp64, KV head g = h // (Hq/Hkv); cache row
# of (t, g) is ((blk*bs + slot) * Hkv + g) * d. Padding table entries
# and garbage slots past L are never touched.
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_kernel(q_ptr, kc_ptr, vc_ptr, bt_ptr, cl_ptr, cu_ptr, o_ptr,
                  NS, Hq, Hkv, D, BS, MAXB, scale,
                  BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    # find seq s: last s with cu[s] <= i
    s = 0
    for ss in range(0, NS):
        if tl.load(cu_ptr + ss) <= i:
            s = ss
    lo = tl.load(cu_ptr + s)
    L = tl.load(cl_ptr + s)
    n = tl.load(cu_ptr + s + 1) - lo
    p = L - n + (i - lo)
    g = h // (Hq // Hkv)
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    q = tl.load(q_ptr + (i * Hq + h) * D + offs_d, mask=dm,
                other=0.0).to(tl.float64)
    # pass 1: max over the causal prefix
    mx = tl.full((), -1e30, dtype=tl.float64)
    for t in range(0, p + 1):
        blk = tl.load(bt_ptr + s * MAXB + t // BS)
        row = (blk * BS + t % BS) * Hkv + g
        kv = tl.load(kc_ptr + row * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        sc = tl.sum(q * kv, axis=0) * scale
        if sc > mx:
            mx = sc
    # pass 2: z + V-accumulator
    z = tl.zeros((), dtype=tl.float64)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for t in range(0, p + 1):
        blk = tl.load(bt_ptr + s * MAXB + t // BS)
        row = (blk * BS + t % BS) * Hkv + g
        kv = tl.load(kc_ptr + row * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        sc = tl.sum(q * kv, axis=0) * scale
        w = tl.exp(sc - mx)
        z += w
        vv = tl.load(vc_ptr + row * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        acc += w * vv
    tl.store(o_ptr + (i * Hq + h) * D + offs_d, (acc / z).to(tl.float32),
             mask=dm)


def solve(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q,
          output, num_seqs, total_q, num_q_heads, num_kv_heads, head_dim,
          block_size, max_blocks_per_seq):
    bt = block_table.to(torch.int32).contiguous()
    cl = context_lens.to(torch.int32).contiguous()
    cu = cu_seqlens_q.to(torch.int32).contiguous()
    Qw = Q.contiguous()
    Kc = K_cache.contiguous()
    Vc = V_cache.contiguous()
    _paged_kernel[(total_q, num_q_heads)](
        Qw, Kc, Vc, bt, cl, cu, output,
        num_seqs, num_q_heads, num_kv_heads, head_dim, block_size,
        max_blocks_per_seq, 1.0 / (head_dim ** 0.5),
        triton.next_power_of_2(head_dim))
