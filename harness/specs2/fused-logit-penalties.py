# Phase-2 spec: fused-logit-penalties (LeetGPU #121, medium).
# Per request b: seen[v] = token v in prompt OR generated; cnt[v] =
# occurrences in GENERATED only. z = logits[b,v]; if seen: z = z/r if
# z>0 else z*r; if cnt>0: z -= freq*cnt; z -= presence. -1 = padding.
# Order matters (repetition BEFORE additive). fp32, tol 1e-5 vs fp64
# ref. Cases mirror the CUDA spec incl. the statement example.
import torch


def _reference(logits, prompt, gen, pres, freq, rep, B, V, P, G):
    out = torch.zeros(B, V, dtype=torch.float64, device="cuda")
    ld = logits.double()
    for b in range(B):
        cnt = torch.zeros(V, dtype=torch.float64, device="cuda")
        seen = torch.zeros(V, dtype=torch.bool, device="cuda")
        pt = prompt[b]
        gt = gen[b]
        valid_p = pt[pt >= 0].long()
        valid_g = gt[gt >= 0].long()
        seen[valid_p] = True
        seen[valid_g] = True
        cnt.scatter_add_(0, valid_g, torch.ones(len(valid_g),
                           dtype=torch.float64, device="cuda"))
        z = ld[b].clone()
        mult = torch.where(z > 0, 1.0 / rep[b], rep[b])
        z = torch.where(seen, z * mult, z)
        z = z - freq[b] * cnt
        z = torch.where(cnt > 0, z - pres[b], z)
        out[b] = z
    return out


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(121)
    # statement example
    logits = torch.tensor([[1.0, -2.0, 3.0, 0.5, 0.0, -1.0],
                           [2.0, 1.0, -1.0, 0.0, 4.0, -3.0]], device="cuda")
    prompt = torch.tensor([[1, 3, -1], [0, 0, 2]], dtype=torch.int32,
                          device="cuda")
    gen = torch.tensor([[2, 2, 5, -1], [4, -1, -1, -1]], dtype=torch.int32,
                       device="cuda")
    pres = torch.tensor([0.5, 1.0], device="cuda")
    freq = torch.tensor([0.25, 0.5], device="cuda")
    rep = torch.tensor([2.0, 1.0], device="cuda")
    out = torch.full((2, 6), 777.0, device="cuda")
    cases.append((logits, prompt, gen, pres, freq, rep, out, 2, 6, 3, 4))
    specs = [(2, 8, 2, 2), (4, 16, 8, 8), (3, 33, 6, 5), (8, 4096, 256, 128)]
    for B, V, P, G in specs:
        logits = torch.empty(B, V, device="cuda").uniform_(-50, 50,
                                                           generator=g)
        prompt = torch.randint(-1, V, (B, P), device="cuda",
                               generator=g).int()
        gen = torch.randint(-1, V, (B, G), device="cuda",
                            generator=g).int()
        pres = torch.empty(B, device="cuda").uniform_(0, 2, generator=g)
        freq = torch.empty(B, device="cuda").uniform_(0, 2, generator=g)
        rep = torch.empty(B, device="cuda").uniform_(0.5, 2, generator=g)
        out = torch.full((B, V), 777.0, device="cuda")
        cases.append((logits, prompt, gen, pres, freq, rep, out, B, V, P, G))
    # all-padding
    B, V, P, G = 2, 8, 2, 2
    logits = torch.empty(B, V, device="cuda").uniform_(-50, 50, generator=g)
    prompt = torch.full((B, P), -1, dtype=torch.int32, device="cuda")
    gen = torch.full((B, G), -1, dtype=torch.int32, device="cuda")
    pres = torch.empty(B, device="cuda").uniform_(0, 2, generator=g)
    freq = torch.empty(B, device="cuda").uniform_(0, 2, generator=g)
    rep = torch.empty(B, device="cuda").uniform_(0.5, 2, generator=g)
    out = torch.full((B, V), 777.0, device="cuda")
    cases.append((logits, prompt, gen, pres, freq, rep, out, B, V, P, G))
    return cases


def check(args):
    logits, prompt, gen, pres, freq, rep, out, B, V, P, G = args
    ref = _reference(logits, prompt, gen, pres, freq, rep, B, V, P, G)
    return torch.allclose(out, ref.float(), atol=1e-5, rtol=1e-5)
