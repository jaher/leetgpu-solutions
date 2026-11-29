# Phase-2 spec: top-p-sampling (LeetGPU #60).
# Deterministic top-p sampling: softmax -> stable sort desc -> cumsum ->
# nucleus cutoff -> PCG-hash uniforms -> exponential race argmax.
# Exact compare (int32 token). Perf vocab 50000.
import torch


def _pcg_hash(x):
    state = (x * 747796405 + 2891336453) & 0xFFFFFFFF
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & 0xFFFFFFFF
    return (word >> 22) ^ word


def cases():
    cases = []
    fixed = [
        (torch.tensor([1.0, 2.0, 3.0], device="cuda"), 0.95, 123),
        (torch.randn(10, device="cuda"), 0.9, 456),
        (torch.randn(100, device="cuda") * 5.0, 0.85, 789),
        (torch.tensor([10.0] + [0.0] * 49, device="cuda"), 0.5, 111),
        (torch.randn(500, device="cuda") * 3.0, 0.92, 222),
        (torch.linspace(-5, 5, 200, device="cuda"), 0.8, 333),
    ]
    for lg, p, seed in fixed:
        st = torch.zeros(1, device="cuda", dtype=torch.int32)
        cases.append((lg, torch.tensor([p], device="cuda"),
                      torch.tensor([seed], device="cuda", dtype=torch.int32),
                      st, lg.numel()))
    lg = torch.randn(50000, device="cuda") * 3.0
    st = torch.zeros(1, device="cuda", dtype=torch.int32)
    cases.append((lg, torch.tensor([0.9], device="cuda"),
                  torch.tensor([999], device="cuda", dtype=torch.int32),
                  st, 50000))
    return cases


def check(args):
    logits, p, seed, sampled_token, vocab_size = args
    p_value = p.item()
    seed_value = seed.item()
    max_logit = torch.max(logits)
    exp_logits = torch.exp(logits - max_logit)
    probs = exp_logits / torch.sum(exp_logits)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, stable=True)
    cumsum = torch.cumsum(sorted_probs, dim=0)
    cutoff_idx = torch.searchsorted(cumsum, p_value, right=False).item()
    cutoff_idx = min(cutoff_idx + 1, vocab_size)
    nucleus_probs = sorted_probs[:cutoff_idx]
    nucleus_indices = sorted_indices[:cutoff_idx]
    nucleus_probs = nucleus_probs / torch.sum(nucleus_probs)
    seed_hash = _pcg_hash(torch.tensor(seed_value & 0xFFFFFFFF, device=logits.device))
    bits = _pcg_hash((seed_hash + nucleus_indices) & 0xFFFFFFFF)
    u = (bits.double() + 0.5) / 2**32
    sampled_idx = torch.argmax(nucleus_probs.double() / -torch.log(u)).item()
    return sampled_token.item() == nucleus_indices[sampled_idx].item()
