# Triton Transcript — Shared-Prefix Cascade Attention (LeetGPU #88)

## Goal

Phase-2 Triton port of cascade attention: every sequence shares K/V
prefix (H, P, D); suffix query i attends to all prefix keys + causal
suffix keys 0..i of its own sequence. fp32, fp64 reference, tol
atol=rtol=1e-4. prefix_len may be 0. Perf B=16, H=32, P=4096, L=256,
D=128.

## Design

Flash-style online softmax, one program per (b, h, query-block), ONE
key loop that visits BOTH sources in order — prefix keys [0, P)
(Kp/Vp indexed by head only), then suffix keys [0, L) with the causal
mask rn <= rm. The online-softmax running (max, sum, acc) state merges
the two sources exactly — no explicit LSE bookkeeping needed. Scores
via BK-chunked ieee dots; V updates single-shot full-width (BD=128 ≥
head_dim, per the varlen #102 lesson).

## Development

### Attempt 1: two kernel bugs found together on case 8 (D=128)

The first draft's V-update blocks kept the inner BK loop over D from
the score loop — re-loading the SAME (BN, BD) V-tile D/BK times per
key chunk (each iteration also re-applies alpha), roughly 4× the V
contribution at D=128. And BD=64 < D=128 with no d-grid left d ≥ 64
unwritten (777 sentinel visible at d=100). Fixes: single-shot
full-width V update (the varlen #102 lesson applied), BD=128.

### Attempt 2: PASS

All 10 spec cases pass, including the statement example, P=0 plain
causal, single-query sequences, zeros (uniform softmax), large
logits, and prefix≫suffix / suffix≫prefix shapes.

## Result

PASS all 10 shapes. Files:
solutions/shared-prefix-attention/triton.py. Verified with
harness/test_phase2.py triton shared-prefix-attention and
tests/run_exercise.sh shared-prefix-attention.
