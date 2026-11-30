# PyTorch Transcript — Speculative Decoding Verification (LeetGPU #87)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): same semantics, integer
exact output.

## Design

Vectorized over B with an alive mask (T ≤ 16, so the walk is ≤ 16
tensor steps): per position, gather p/q at the draft tokens with
advanced indexing, alpha = clamp(q/p, max=1), accept mask
alive & (u < alpha), write accepted tokens with masked scatter, track
first_rej per sequence. Then one vectorized rejection pass over the
(R,) rejected subset: adj = clamp(q−p, 0) at the rejection positions,
tot = adj.sum(-1), uniform fallback = ceil(r·V−1) clamped for zero
tot, else torch.searchsorted(cumsum(adj)/tot, r, right=False) clamped
to [0, V−1]. Bonus for all-accepted rows via searchsorted over
cumsum(target[b, T−1]).

searchsorted with right=False returns the first index with cdf[idx]
>= r — exactly the reference's "first v with acc/total >= r" scan.

## Development

### Attempt 1: dtype mismatch on masked scatter

new_tok was created with torch.full_like(rr, −1) where rr (the
rejection r values) is float — indexing-put then failed with
"destination Float, source Long". Fixed by constructing new_tok
explicitly as torch.long. (The out= gaps and dtype-agreement lessons
keep applying: every intermediate tensor needs its dtype stated.)

### Attempt 2: PASS

All 13 spec cases pass with exact integer equality.

## Result

PASS all 13 shapes. Files:
solutions/speculative-decoding-verification/pytorch.py. Verified with
harness/test_phase2.py pytorch speculative-decoding-verification.
