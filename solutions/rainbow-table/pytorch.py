# Rainbow table (LeetGPU #24) — pure PyTorch (no custom CUDA) on the GB10.
# FNV-1a hash applied R times to each int32 element; output uint32.
# All arithmetic in int64 then masked to 32 bits (matching the reference),
# since int32 overflow in torch would wrap differently than the hash spec.
import torch

FNV_PRIME = 16777619
OFFSET_BASIS = 2166136261


def _fnv1a_hash(x: torch.Tensor) -> torch.Tensor:
    x_int = x.to(torch.int64)
    hash_val = torch.full_like(x_int, OFFSET_BASIS, dtype=torch.int64)
    for byte_pos in range(4):
        byte = (x_int >> (byte_pos * 8)) & 0xFF
        hash_val = (hash_val ^ byte) * FNV_PRIME
        hash_val = hash_val & 0xFFFFFFFF
    return hash_val


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, r: int):
    current = inp
    for _ in range(r):
        current = _fnv1a_hash(current).to(torch.int32)
    out.copy_(current.view(torch.uint32))
