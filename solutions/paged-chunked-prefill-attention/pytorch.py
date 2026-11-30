# Paged Chunked Prefill Attention (LeetGPU #145, hard) — PyTorch.
# Mixed batch (decodes + prefill chunks) over a paged KV cache, GQA.
# Per sequence: gather its causal cache rows through the block table,
# then per query token a causal-prefix masked softmax against the KV
# head g = h // (Hq/Hkv). fp64 math; padding table entries and slots
# past context_lens are never touched (only positions 0..p gathered).
import torch


def solve(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q,
          output, num_seqs, total_q, num_q_heads, num_kv_heads, head_dim,
          block_size, max_blocks_per_seq):
    Qd = Q.double()
    Kf = K_cache.double().view(-1, head_dim)
    Vf = V_cache.double().view(-1, head_dim)
    btd = block_table.long()
    cld = context_lens.long()
    cud = cu_seqlens_q.long()
    scale = 1.0 / (head_dim ** 0.5)
    out = output.view(total_q, num_q_heads, head_dim)
    Hr = num_q_heads // num_kv_heads
    for s in range(num_seqs):
        lo, hi = int(cud[s]), int(cud[s + 1])
        n = hi - lo
        L = int(cld[s])
        nb = (L + block_size - 1) // block_size
        # sequence cache row base: (blk*bs + slot) * (Hkv*d) + g*d
        blks = btd[s, :nb]
        slots = torch.arange(L, device=Q.device)
        # cache row of (token t, kv head g): (blk*bs + slot) * Hkv + g
        tokrows = (blks[slots // block_size] * block_size +
                   slots % block_size) * num_kv_heads
        for i in range(n):
            p = L - n + i
            qi = lo + i
            for h in range(num_q_heads):
                g = h // Hr
                base = tokrows[:p + 1] + g
                ki = Kf[base]                       # (p+1, d)
                vi = Vf[base]
                sc = ki @ Qd[qi, h] * scale
                w = torch.softmax(sc, dim=0)
                out[qi, h] = (w @ vi).float()
