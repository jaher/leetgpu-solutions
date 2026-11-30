# Fused Logit Penalties (LeetGPU #121) — Triton on the GB10 (sm_121).
# Two stages: (1) count kernel — one program per (batch, chunk of the
# P+G token lists) atomically... no atomics needed: counts via a
# scatter — instead one program per batch builds seen/cnt with
# tl.atomic_add on int32 (cheap, lists are short). Simpler:
# host-side pre-pass with torch scatter (the lists are tiny), then a
# pure elementwise penalty kernel over (B, V) — the fusion the problem
# asks for is the (B, V) sweep, which is where all the time goes.
# Elementwise kernel: one program per (b, V-chunk) applies the three
# penalties in order.
import torch
import triton
import triton.language as tl


@triton.jit
def _penalty_kernel(logits_ptr, seen_ptr, cnt_ptr, pres_ptr, freq_ptr,
                    rep_ptr, out_ptr, V, BV: tl.constexpr):
    b = tl.program_id(0)
    pv = tl.arange(0, BV)
    vmask = pv < V
    z = tl.load(logits_ptr + b * V + pv, mask=vmask, other=0.0)
    seen = tl.load(seen_ptr + b * V + pv, mask=vmask, other=0) != 0
    cnt = tl.load(cnt_ptr + b * V + pv, mask=vmask, other=0.0)
    pres = tl.load(pres_ptr + b)
    freq = tl.load(freq_ptr + b)
    rep = tl.load(rep_ptr + b)
    # 1. repetition: divide positive, multiply otherwise (seen only)
    z = tl.where(seen & (z > 0), z / rep, z)
    z = tl.where(seen & (z <= 0), z * rep, z)
    # 2. frequency (scaled by generated count)
    z = z - freq * cnt
    # 3. presence (flat, generated only)
    z = tl.where(cnt > 0, z - pres, z)
    tl.store(out_ptr + b * V + pv, z, mask=vmask)


def solve(logits: torch.Tensor, prompt_tokens: torch.Tensor,
          output_tokens: torch.Tensor, presence_penalty: torch.Tensor,
          frequency_penalty: torch.Tensor, repetition_penalty: torch.Tensor,
          output: torch.Tensor, B: int, V: int, P: int, G: int):
    seen = torch.zeros(B, V, device="cuda", dtype=torch.int32)
    cnt = torch.zeros(B, V, device="cuda", dtype=torch.float32)
    pt = prompt_tokens.long()
    gt = output_tokens.long()
    ones = torch.ones(1, device="cuda", dtype=torch.float32)
    for b in range(B):
        vp = pt[b][pt[b] >= 0]
        vg = gt[b][gt[b] >= 0]
        seen[b, vp] = 1
        seen[b, vg] = 1
        cnt[b].scatter_add_(0, vg, torch.ones(len(vg), device="cuda",
                                              dtype=torch.float32))
    BV = 4096
    _penalty_kernel[(B,)](logits, seen, cnt, presence_penalty,
                          frequency_penalty, repetition_penalty, output,
                          V, BV=BV, num_warps=8)
