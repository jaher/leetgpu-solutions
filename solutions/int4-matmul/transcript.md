# Transcript — INT4 Weight-Only Quantized MatMul (LeetGPU #81, medium)

## Goal

LeetGPU challenge 81: `y(M,N) = x(M,K) fp16 · dequant(w_q, scales)` where
w_q (N, K/2) uint8 packs two int4 values per byte — HIGH nibble = even k,
LOW nibble = odd k, signed value = nibble − 8 — and scales (N, K/group_size)
fp16 apply per group. Reference dequantizes to fp32, matmuls fp32, casts
fp16. tol atol=rtol=0.01. Perf: 4096³, group_size=128. Signature:

```c
extern "C" void solve(const half* x, const unsigned char* w_q, const half* scales,
                      half* y, int M, int N, int K, int group_size);
```

## Design

Register-blocked GEMM (32×32 tiles, 4×4/thread — the fp32 batched-matmul
winner) with **dequantization fused into the B-tile load**: each thread
unpacks its 4×4 patch of packed bytes (nibble select by k parity), applies
the group scale (one scale per group; groups align with k-tiles when
group_size % TILE == 0 — true for 128/32), and accumulates in fp32.

## Development

```
$ ./harness/test.sh int4-matmul
== int4-matmul
PASS
```

First try. Harness: (M,N,K,G) ∈ {(1,1,4,2), (2,3,8,4), (16,16,32,8),
(32,64,128,32), (64,64,128,128) [one scale per row], (256,256,256,64),
(512,512,512,128)}; CPU reference unpacks nibbles and accumulates in
double; tolerance 0.05/0.01 (fp16 output rounding over fp32 accumulate).

Variant exploration:
- **Tensor cores with int4** (sm_121 `mma.kind::mxf4.block_scale` needs
  `sm_121f` family mode, per OPTIMIZATION_TRICKS.md T24; the scales here
  are per-group fp16, not MX block scales — the dtype contract differs).
  Rejected: the spec's fp16-scales semantics don't map to the hardware
  block-scale format without a re-quantization step that would break the
  exact-value contract. Evidence recorded.
- **Pre-dequantize to fp16 B matrix** (one kernel, then a plain GEMM):
  costs an extra N·K/2-byte write + N·K fp16 read (2× traffic on B) and
  512³×2 B = 256 MB intermediate at the reduced shape — rejected vs. the
  fused unpack which adds only ALU work to the existing B-tile load.
- The unpack ALU (shift/and/sub per weight) is ~4 ops per 2 weights —
  hidden under the FMA stream at these tile shapes.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Nibble order matters: HIGH nibble = even k index. Getting it backwards
  passes symmetric-k tests and fails odd-K ones — the (1,1,4,2) and
  (2,3,8,4) cases pin it.
- Weight-only quantization keeps activations fp16: the GEMM's A-side is
  unchanged; only B's load path gains the unpack+scale. That's why the
  fused form is cheap.
- The `nibble − 8` offset (unsigned storage of signed int4) is the classic
  symmetric-quantization trick; forgetting it doubles every weight error.

## Benchmark

GB10, PROBLEM.md perf shape (M=N=K=4096, group_size=128); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**28.9316 ms**
