# Mojo Transcript — Speculative Decoding Verification (LeetGPU #87)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp32 accumulation in EXACTLY the reference's
order (integer output → exact match → summation order is semantics).

## Design

One THREAD per sequence (grid (B,), block_dim=1) — the accept/reject
chain is serial per sequence; sequences run in parallel. All V-wide
work (adjusted total, inverse CDF, bonus CDF) is a plain scalar fp32
loop in the reference's accumulation order. No atomics, no shared
state between threads. Self-checks 5 shapes (1×1×4 mixed, 4×4×16
accept-all, 4×8×64, 8×8×256, 4×6×30 non-pow2 vocab) against a
host reference implementing the identical sequential algorithm.

## Development

### Attempt 1: `out` reserved word — compile error

The kernel parameter was named `out` — reserved in Mojo 1.2 (memory
rule, fourth hit after OLS #33, count-2d #44, integral-image #77).
Renamed to outb. Also `ceil` needed an explicit std.math import
(fp32 ceil, not a truncation stand-in).

### Attempt 2: output buffer not prefilled — garbage in unreached slots

The kernel writes only reached positions (the spec's contract: the
CALLER prefills output_tokens with 0). Neither hout nor dout was
zeroed, so unreached positions held allocator garbage (e.g. 1012301811
at b=0 positions 2–4 while the reference wanted 0). Fix: zero hout and
copy it to dout before the kernel launch. The pytorch/triton paths
were immune (torch.zeros / output_tokens.zero_() in solve).

### Attempt 3: PASS

All 5 self-check shapes pass with exact integer equality.

### Lesson

For integer-exact problems, buffer CONTRACTS are part of the spec:
which positions the kernel must write (reached only) and which the
caller must prefill (zeros). Device buffers from enqueue_create_buffer
are uninitialized — any "caller prefills" obligation must be made
explicit in the self-check harness too.

## Result

PASS all 5 self-check shapes. Files:
solutions/speculative-decoding-verification/
speculative_decoding_verification.mojo, mojo.py. Verified with
harness/test_phase2.py mojo speculative-decoding-verification and
tests/run_exercise.sh speculative-decoding-verification.
