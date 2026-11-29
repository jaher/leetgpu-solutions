# Top-p sampling (LeetGPU #60) — Triton on the GB10 (sm_121).
# Custom-kernel softmax (partials max + exp-sum + normalize — the #5
# structure), then torch's stable descending sort + cumsum +
# searchsorted + PCG-hash exponential race on the host/library side.
# The sort is the only part without a Triton primitive (no sort in the
# language); at vocab 50k it's a small fraction of the work.
import torch
import triton
import triton.language as tl


@triton.jit
def _max_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    tl.store(part_ptr + pid, tl.max(v))


@triton.jit
def _smallmax_kernel(part_ptr, s_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=float("-inf"))
    tl.store(s_ptr, tl.max(v))


@triton.jit
def _expsum_kernel(x_ptr, m_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    m = tl.load(m_ptr)
    tl.store(part_ptr + pid, tl.sum(tl.exp(x - m)))


@triton.jit
def _norm_kernel(x_ptr, m_ptr, s_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr)
    s = tl.load(s_ptr)
    tl.store(o_ptr + offs, tl.exp(x - m) / s, mask=mask)


def _pcg_hash(x):
    state = (x * 747796405 + 2891336453) & 0xFFFFFFFF
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & 0xFFFFFFFF
    return (word >> 22) ^ word


def solve(logits: torch.Tensor, p: torch.Tensor, seed: torch.Tensor,
          sampled_token: torch.Tensor, vocab_size: int):
    n = vocab_size
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=logits.device, dtype=torch.float32)
    m = torch.full((1,), float("-inf"), device=logits.device)
    s = torch.zeros(1, device=logits.device)
    probs = torch.empty(n, device=logits.device)
    _max_kernel[grid](logits, part, n, BLOCK=BLOCK)
    _smallmax_kernel[(1,)](part, m, nb, BLOCK=1024)
    _expsum_kernel[grid](logits, m, part, n, BLOCK=BLOCK)
    torch.cuda.synchronize()
    s[0] = part.sum()
    _norm_kernel[grid](logits, m, s, probs, n, BLOCK=BLOCK)
    # library tail: stable sort + cumsum + searchsorted + PCG race
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, stable=True)
    cumsum = torch.cumsum(sorted_probs, dim=0)
    p_value = p.item()
    cutoff_idx = torch.searchsorted(cumsum, p_value, right=False).item()
    cutoff_idx = min(cutoff_idx + 1, vocab_size)
    nucleus_probs = sorted_probs[:cutoff_idx]
    nucleus_indices = sorted_indices[:cutoff_idx]
    nucleus_probs = nucleus_probs / torch.sum(nucleus_probs)
    seed_value = seed.item()
    seed_hash = _pcg_hash(torch.tensor(seed_value & 0xFFFFFFFF, device=logits.device))
    bits = _pcg_hash((seed_hash + nucleus_indices) & 0xFFFFFFFF)
    u = (bits.double() + 0.5) / 2**32
    sampled_idx = torch.argmax(nucleus_probs.double() / -torch.log(u)).item()
    sampled_token[0] = nucleus_indices[sampled_idx]
