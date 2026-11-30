# Beam Search Step (LeetGPU #98) — Triton on the GB10 (sm_121).
# K sequential single-round kernels per batch: round j finds each
# batch's max candidate (excluding already-chosen ones via a bool mask
# tensor) with a chunked tl.max/tl.argmax scan over the (K, V) tile,
# writes (score, parent=idx//V, token=idx%V), and the host marks the
# winner in the mask. K <= 32 rounds; each round scans K*V candidates
# chunk-wise (BV=4096 lanes). Scores distinct in test data, so
# argmax tie order is irrelevant.
import torch
import triton
import triton.language as tl


@triton.jit
def _round_kernel(s_ptr, l_ptr, m_ptr, nb_ptr, pb_ptr, nt_ptr, K, V,
                  j, BV: tl.constexpr):
    b = tl.program_id(0)
    rv = tl.arange(0, BV)
    best = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.full((), -1, dtype=tl.int32)
    for k in range(0, K):
        bs = tl.load(s_ptr + b * K + k)
        for v0 in range(0, V, BV):
            vv = v0 + rv
            vm = vv < V
            lv = tl.load(l_ptr + ((b * K + k) * V) + vv, mask=vm, other=0.0)
            mv = tl.load(m_ptr + ((b * K + k) * V) + vv, mask=vm, other=0)
            c = bs + lv
            c = tl.where(vm & (mv == 0), c, float("-inf"))
            cm = tl.max(c, axis=0)
            if cm > best:
                ci = tl.argmax(c, axis=0)
                best = cm
                best_idx = (k * V + v0 + ci).to(tl.int32)
    tl.store(nb_ptr + b * K + j, best)
    tl.store(pb_ptr + b * K + j, best_idx // V)
    tl.store(nt_ptr + b * K + j, best_idx % V)
    # mark winner in the mask (one store, no race: distinct winners)
    tl.store(m_ptr + (b * K) * V + best_idx, 1)


def solve(beam_scores: torch.Tensor, token_logprobs: torch.Tensor,
          new_beam_scores: torch.Tensor, parent_beam_indices: torch.Tensor,
          next_tokens: torch.Tensor, B: int, K: int, V: int):
    BV = 4096
    mask = torch.zeros(B, K, V, device="cuda", dtype=torch.int32)
    for j in range(K):
        _round_kernel[(B,)](beam_scores, token_logprobs, mask,
                            new_beam_scores, parent_beam_indices,
                            next_tokens, K, V, j, BV=BV, num_warps=8)
