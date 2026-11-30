# PyTorch Transcript — Causal Depthwise Conv1d (LeetGPU #90)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): depthwise causal conv via
F.conv1d.

## Design

Three ops: permute to (B, D, L), F.pad(left K−1), F.conv1d(weight
.reshape(D, 1, K), bias, groups=D), permute back, copy_. The weight
goes in UNflipped: conv1d's Σ wt[k]·xp[l+k] over the left-padded input
is algebraically the harness's Σ w[k]·x[l+k−(K−1)] — verified
numerically against the fp64 reference on all 11 shapes (the doc's
example uses the opposite kernel order and contradicts the grading
harness; noted in the spec).

## Development

### Spec authoring bug (not a solve bug): tensor-view aliasing

The first draft of the spec's fp64 reference used `acc = bd[d]` — a
0-d VIEW into the bias tensor — then `acc += ...` mutated the bias,
leaking each l's contribution into every later l (l=1 got 0.7585
instead of 0.5756). Symptom: cross-check vs F.conv1d failed on
multi-L cases while the harness convention looked wrong. Fixed with
`acc = bd[d] + 0.0` (a copy). Lesson: in torch, `row = tensor[i]`
plus in-place ops is a write-through — scalars from tensors must be
copied before accumulating.

## Result

PASS all 11 shapes. Files:
solutions/causal-depthwise-conv1d/pytorch.py. Verified with
harness/test_phase2.py pytorch causal-depthwise-conv1d.
