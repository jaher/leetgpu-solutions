# Top-p sampling (LeetGPU #60) — pure PyTorch on the GB10.
# The reference chain verbatim (the PCG hash and exponential race are
# deterministic — the exact-compare contract requires the same math).
import torch


def _pcg_hash(x):
    state = (x * 747796405 + 2891336453) & 0xFFFFFFFF
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & 0xFFFFFFFF
    return (word >> 22) ^ word


def solve(logits: torch.Tensor, p: torch.Tensor, seed: torch.Tensor,
          sampled_token: torch.Tensor, vocab_size: int):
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
    sampled_token[0] = nucleus_indices[sampled_idx]
