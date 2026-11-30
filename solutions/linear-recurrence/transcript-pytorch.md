# PyTorch Transcript — Linear Recurrence (LeetGPU #82, medium)

## Goal

Phase-2 pure-PyTorch port of h[b,t]=a[b,t]·h[b,t−1]+x[b,t] (no custom
CUDA, no python-level sequential loop over L).

## Design

Blelloch-style doubling scan over the associative pair op
(a1,x1)⊕(a2,x2)=(a1·a2, a2·x1+x2), expressed as log2(L) shifted tensor
updates:

    x[:, off:] = a[:, off:] * x[:, :-off] + x[:, off:]   (with clones)
    a[:, off:] = a[:, off:] * a[:, :-off]

Pure tensor ops — 14 launches at L=16384 — handles a=0, a=1, and tiny
a uniformly. Output via copy_.

## Development

### Attempt 1: cumprod/cumsum closed form — NaNs on a=0 and tiny a

The textbook closed form h[t] = P[t]·Σ_{s≤t} x[s]/P[s] with
P = cumprod(a) divides by zero whenever a contains an exact 0 (spec
case: a=0 ⇒ h=x) or when the product underflows to 0 (a ∈ [0,1) with
L=4096: min a ~9e-6, P hits 0 well before t=4096). The spec's a=1
(cumsum) case passed, masking the issue on easy cases. Replaced with
the doubling scan, which needs no division.

### Lesson

The cumprod closed form is only valid when P stays bounded away from
0 — for SSM-style a ∈ [0,1) it underflows at a few thousand steps.
The associative-scan formulation is strictly more robust and the same
shape as the Triton kernel (pair op, doubling), making the two
implementations trivially cross-checkable.

## Result

PASS all 7 shapes. Files: solutions/linear-recurrence/pytorch.py.
Verified with harness/test_phase2.py pytorch linear-recurrence.
