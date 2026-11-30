# Speculative Decoding Verification (LeetGPU #87) — Triton on the GB10
# (sm_121). One program per sequence: the sequential walk is inherently
# serial per sequence (accept/reject chain), but each position's V-wide
# work (adjusted distribution, inverse CDF) parallelizes over the
# vocab. The walk runs as a scalar loop over T; per position the draft
# token's q/p come from scalar gathers, and on rejection the V-wide
# adjusted CDF is accumulated with masked tl.sum reductions (chunked
# over V for large vocabs). Integer output — exact semantics: accept
# iff u < alpha (fp32 compare), searchsorted-left CDF with fp32
# accumulation matching the reference's float acc order.
import torch
import triton
import triton.language as tl


@triton.jit
def _verify_kernel(dt_ptr, dp_ptr, tp_ptr, us_ptr, out_ptr, T, V,
                   BV: tl.constexpr):
    b = tl.program_id(0)
    rv = tl.arange(0, BV)
    vmask = rv < V
    # walk positions serially
    alive = True
    for i in range(0, T):
        if alive:
            tok = tl.load(dt_ptr + b * T + i)
            p_tok = tl.load(dp_ptr + (b * T + i) * V + tok)
            q_tok = tl.load(tp_ptr + (b * T + i) * V + tok)
            alpha = q_tok / p_tok
            alpha = tl.minimum(alpha, 1.0)
            u = tl.load(us_ptr + b * (T + 1) + i)
            if u < alpha:
                tl.store(out_ptr + b * (T + 1) + i, tok)
            else:
                alive = False
                # adjusted distribution and its total (fp32, chunked)
                r = tl.load(us_ptr + b * (T + 1) + T)
                total = 0.0
                for v0 in range(0, V, BV):
                    vv = v0 + rv
                    vm = vv < V
                    dv = tl.load(tp_ptr + (b * T + i) * V + vv, mask=vm,
                                 other=0.0) - \
                         tl.load(dp_ptr + (b * T + i) * V + vv, mask=vm,
                                 other=0.0)
                    dv = tl.where(vm & (dv > 0.0), dv, 0.0)
                    total += tl.sum(dv, axis=0)
                if total > 0.0:
                    # inverse CDF: first v with cumsum(adj)[v]/total >= r
                    # scan chunks, accumulate running sum, find the chunk
                    # containing the answer, then refine within it
                    acc = 0.0
                    found = False
                    res = V - 1
                    for v0 in range(0, V, BV):
                        vv = v0 + rv
                        vm = vv < V
                        dv = tl.load(tp_ptr + (b * T + i) * V + vv, mask=vm,
                                     other=0.0) - \
                             tl.load(dp_ptr + (b * T + i) * V + vv, mask=vm,
                                     other=0.0)
                        dv = tl.where(vm & (dv > 0.0), dv, 0.0)
                        pc = tl.cumsum(dv, axis=0) + acc   # cumsum incl prior
                        hit = (~found) & vm & (pc / total >= r)
                        # first hit within this chunk
                        hit_any = tl.sum(tl.where(hit, 1, 0), axis=0) > 0
                        ch = tl.min(tl.where(hit, vv, V), axis=0)
                        if hit_any:
                            res = ch
                            found = True
                        acc += tl.sum(dv, axis=0)
                    tl.store(out_ptr + b * (T + 1) + i, res)
                else:
                    # uniform fallback: first v with (v+1)/V >= r
                    fv = tl.ceil(r * V - 1.0)
                    fv = tl.maximum(fv, 0.0)
                    fv = tl.minimum(fv, V - 1.0)
                    tl.store(out_ptr + b * (T + 1) + i, fv.to(tl.int32))
    if alive:
        # bonus token from cumsum(target[b, T-1]) — fp32 running acc
        r = tl.load(us_ptr + b * (T + 1) + T)
        acc = 0.0
        found = False
        res = V - 1
        for v0 in range(0, V, BV):
            vv = v0 + rv
            vm = vv < V
            tv = tl.load(tp_ptr + (b * T + (T - 1)) * V + vv, mask=vm,
                         other=0.0)
            tv = tl.where(vm, tv, 0.0)
            pc = tl.cumsum(tv, axis=0) + acc
            hit = (~found) & vm & (pc >= r)
            hit_any = tl.sum(tl.where(hit, 1, 0), axis=0) > 0
            ch = tl.min(tl.where(hit, vv, V), axis=0)
            if hit_any:
                res = ch
                found = True
            acc += tl.sum(tv, axis=0)
        tl.store(out_ptr + b * (T + 1) + T, res)


def solve(draft_tokens: torch.Tensor, draft_probs: torch.Tensor,
          target_probs: torch.Tensor, uniform_samples: torch.Tensor,
          output_tokens: torch.Tensor, B: int, T: int, V: int):
    BV = 1024
    _verify_kernel[(B,)](draft_tokens, draft_probs, target_probs,
                         uniform_samples, output_tokens, T, V, BV=BV,
                         num_warps=8)
