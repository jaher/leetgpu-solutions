# Phase-2 spec: paged-attention (LeetGPU #86, medium).
# Decode attention over a paged KV cache: K/V (num_blocks, B, H, D),
# block_table (batch, max_blocks) int32 maps logical->physical blocks,
# context_lens (batch,) int32. Token t of seq s lives at
# K_cache[block_table[s, t//B], t % B, h, :]. scores = Q·K/sqrt(D),
# softmax over ALL context_lens[s] positions (no causal mask — decode
# attends to the whole context), out = softmax @ V. fp32, fp64 ref
# (mirrors CUDA harness), tol atol=rtol=1e-3. Perf b=8 h=32 D=128
# B=16 ctx=2048 (reduced ctx here).
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(86)
    specs = [(1, 1, 4, 2, 2), (1, 2, 8, 4, 4), (3, 2, 8, 4, 6),
             (4, 4, 32, 16, 64), (4, 8, 64, 16, 128), (2, 4, 32, 16, 30)]
    for batch, H, D, B, ctx in specs:
        max_blocks = (ctx + B - 1) // B
        pool = batch * max_blocks + 2
        q = torch.empty(batch, H, D, device="cuda").uniform_(-2, 2, generator=g)
        k = torch.empty(pool, B, H, D, device="cuda").uniform_(-2, 2, generator=g)
        v = torch.empty(pool, B, H, D, device="cuda").uniform_(-2, 2, generator=g)
        # block table: distinct physical blocks per sequence (permuted)
        perm = torch.randperm(pool, generator=torch.Generator().manual_seed(86 + batch * 100 + H)).int().cuda()
        bt = perm[: batch * max_blocks].view(batch, max_blocks).contiguous()
        cl = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
        out = torch.full((batch, H, D), 777.0, device="cuda")
        cases.append((q, k, v, bt, cl, out, batch, H, D, B, max_blocks))
    # perf-lite: b=8 h=32 D=128 B=16 ctx=256 (fp64 ref cost manageable)
    batch, H, D, B, ctx = 8, 32, 128, 16, 256
    max_blocks = (ctx + B - 1) // B
    pool = batch * max_blocks + 2
    q = torch.empty(batch, H, D, device="cuda").uniform_(-2, 2, generator=g)
    k = torch.empty(pool, B, H, D, device="cuda").uniform_(-2, 2, generator=g)
    v = torch.empty(pool, B, H, D, device="cuda").uniform_(-2, 2, generator=g)
    perm = torch.randperm(pool, generator=torch.Generator().manual_seed(86 + batch * 100 + H)).int().cuda()
    bt = perm[: batch * max_blocks].view(batch, max_blocks).contiguous()
    cl = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
    out = torch.full((batch, H, D), 777.0, device="cuda")
    cases.append((q, k, v, bt, cl, out, batch, H, D, B, max_blocks))
    return cases


def check(args):
    q, k, v, bt, cl, out, batch, H, D, B, mb = args
    scale = 1.0 / (D ** 0.5)
    qd = q.double()
    kd = k.double()
    vd = v.double()
    ref = torch.empty(batch, H, D, dtype=torch.float64, device="cuda")
    for s in range(batch):
        L = int(cl[s])
        # gather K/V for all heads of this sequence: (L, H, D)
        idx = bt[s, : (L + B - 1) // B].long()          # physical blocks
        kk = kd[idx].reshape(-1, H, D)[:L]              # (L, H, D)
        vv = vd[idx].reshape(-1, H, D)[:L]
        sc = torch.einsum('hd,lhd->hl', qd[s], kk) * scale
        p = torch.softmax(sc, dim=-1)
        ref[s] = torch.einsum('hl,lhd->hd', p, vv)
    return torch.allclose(out, ref.float(), atol=1e-3, rtol=1e-3)
