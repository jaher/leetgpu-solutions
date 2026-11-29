# Phase-2 spec: token-embedding-layer (LeetGPU #106).
# out[b,t,:] = LayerNorm(tok_emb[token_ids[b,t]] + pos_emb[position_ids[t]])
# (gamma/beta affine). atol=rtol=1e-4. Perf B=32, T=512, V=30000, P=2048,
# D=768.
import torch


def _mk(b, t, v, p, d, eps=1e-5, lo=-1.0, hi=1.0, glo=0.5, ghi=1.5,
        blo=-0.5, bhi=0.5):
    tok_ids = torch.randint(0, v, (b, t), device="cuda", dtype=torch.int32)
    pos_ids = torch.randint(0, p, (t,), device="cuda", dtype=torch.int32)
    tok_e = torch.empty(v, d, device="cuda").uniform_(lo, hi)
    pos_e = torch.empty(p, d, device="cuda").uniform_(lo, hi)
    gamma = torch.empty(d, device="cuda").uniform_(glo, ghi)
    beta = torch.empty(d, device="cuda").uniform_(blo, bhi)
    out = torch.full((b, t, d), 777.0, device="cuda")
    return (tok_ids, pos_ids, tok_e, pos_e, gamma, beta, out, b, t, v, p, d, eps)


def cases():
    return [
        _mk(2, 4, 10, 8, 4),
        _mk(1, 1, 5, 5, 2),
        _mk(8, 64, 256, 128, 64),
        _mk(3, 17, 100, 33, 48),
        _mk(5, 100, 1000, 255, 192),
        _mk(32, 512, 30000, 2048, 768, lo=-0.3, hi=0.3),
    ]


def check(args):
    tok_ids, pos_ids, tok_e, pos_e, gamma, beta, out, b, t, v, p, d, eps = args
    tok = tok_e[tok_ids.long()]
    pos = pos_e[pos_ids.long()]
    summed = tok + pos.unsqueeze(0)
    mean = summed.mean(dim=-1, keepdim=True)
    var = summed.var(dim=-1, keepdim=True, unbiased=False)
    ref = (summed - mean) * torch.rsqrt(var + eps) * gamma + beta
    return torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
