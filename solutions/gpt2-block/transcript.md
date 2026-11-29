# gpt2-block — transcript

## Goal

LeetGPU #74 (hard). One full GPT-2 124M decoder block in a single `solve` call:
pre-norm, d_model = 768, 12 heads (d_k = 64), ffn = 3072, seq_len up to 4096
(perf shape 1024). All 7,087,872 parameters arrive packed in one buffer with
statement-fixed offsets. LN eps 1e-5; GELU must be the tanh approximation;
attention is NON-causal (unlike most LLM blocks).

FLOP budget at T = 1024: 4 GEMMs (QKV 1024×768×2304, attn-proj 1024×768×768,
fc 1024×768×3072, proj 1024×3072×768) ≈ 14.5 GFLOP, plus 12 heads of
1024×1024 attention ≈ 3.2 GFLOP — 17.7 GFLOP total.

## Design

Five house-pattern kernels composed in a 9-step pipeline (no unpacking pass —
the packed weight buffer is aliased by raw pointers at the statement offsets):

1. `gpt2_ln_kernel` — block-per-row LayerNorm, double mean/variance over an
   smem-staged row (the stats precision lesson from #131), γ+β applied on
   write.
2. `gpt2_gemm_kernel` — the regblock (64×64 tile, 16×16 threads, 4×4 register
   micro-tile, [GK][GB+1] smem pad), with a bias epilogue. Used for QKV,
   attn-proj, and final proj.
3. `gpt2_gemm_gelu_kernel` — same regblock, GELU-tanh fused into the epilogue
   for the fc pass.
4. `gpt2_attn_kernel` — the #12 flash-attention kernel (warp-per-row,
   lane-per-key online softmax, float4 K/V staging, (m, L, acc) butterfly
   merge), instantiated 12 times via `head_off = h·64` on the packed QKV
   buffer (Q at column 0, K at 768, V at 1536, row stride 2304).
5. `gpt2_add_kernel` — residual adds.

Pipeline: LN1 → QKV GEMM → 12× flash-attn → attn-proj → residual →
LN2 → fc+GELU GEMM → proj GEMM → residual. All launches stream-ordered; the
per-call scratch (xhat, qkv, attn, x1, xhat2, ffn, proj ≈ 26 MB at T=1024) is
cudaMalloc'd/freed per call.

## Development with failures

1. **The head loop that wasn't (first run).** The first cut launched the
   attention kernel ONCE with `head_off = 0` — only head 0's columns were
   computed, and the remaining 704 columns of the attn buffer stayed at
   allocation garbage (1.8e34-scale values), poisoning everything downstream.
   Symptom signature: row 0 of the T=4 probe matched the CPU reference
   exactly, rows 1+ were wildly off — head 0 is the first 64 columns, so
   every row's first GEMM inputs were partially right. Fix: 12 launches in a
   loop with `head_off = h·64`.
2. **Output stride mismatch (the real lesson).** With the loop in place, rows
   1+ were STILL wrong while row 0 matched, and — critically — the standalone
   attention test (Q/K/V/O all (T, 2304)) passed. The kernel writes output as
   `O + m·d_model + head_off` with d_model = 2304, but the in-block attn
   buffer is (T, 768): rows 1..3 wrote up to 3·2304 = 6912 floats into a
   3072-float buffer, clobbering the adjacent scratch allocations (x1, xhat2,
   ffn). Row 0 (m = 0, offset 0) was the only in-bounds row — exactly the
   observed failure. Fix: give the kernel a separate `o_stride` parameter
   (768) from the input stride (2304). **When a kernel is reused with packed
   multi-tensor inputs, the output layout must be parameterized
   independently — stride assumptions that hold in isolation silently break
   on packed buffers, and the corruption lands on *neighbors*, so the
   failing stage (fc/proj) is not the buggy stage (attention).**
3. The OOB K/V *reads* (staging loads rows n0+r for r < 32 even when fewer
   remain) are harmless by construction — lanes with `k_idx ≥ T` never
   consume those smem rows — and were left as-is, matching the #12 kernel.

## Verification

- `harness/specs/gpt2-block.cu`: T=4 (statement example shape), T=1,
  offset-x (x·4+12 stresses LN statistics), T=256, perf shape T=1024 — all
  PASS against a full CPU double reference of the entire block (LN → QKV →
  12-head attention → projections → residuals). Tolerance 2e-3 + 2e-3·|ref|
  (fp32 chain: 1024-deep GEMMs with residual adds).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at T = 1024, best of 5:

| variant | time | throughput |
|---|---|---|
| LN + 4×regblock GEMM + 12× flash-attn | **10.46 ms** | 1.69 TFLOPS effective |

Stage budget at T=1024: GEMMs ≈ 14.5 GFLOP at ~5.5 TFLOPS ≈ 2.6 ms;
attention ≈ 3.2 GFLOP in 12 sequential head launches ≈ 1 ms; the rest is
LN passes (~3 MB×2 streams), residuals, and per-call cudaMalloc of ~26 MB of
scratch (the known ~1-2 ms GB10 allocator tax — a static cache would shave
it, but one block per solve call keeps the code honest and still lands
well inside family range).

## Teaching pass

- **A wrong-stride write is a neighbor-corruption bug.** The attention
  kernel ran, returned, and its own output looked plausible (row 0 was even
  bit-perfect) — the damage appeared two stages later as garbage ffn
  outputs, because the extra bytes landed in unrelated scratch buffers.
  Debugging order that found it fast: verify the *inputs* of the failing
  stage (qkv, attn rows) before suspecting the failing stage. The row-0-
  correct/rows-1+-wrong signature pointed at a stride bug long before the
  buffer arithmetic did.
- **Reuse a kernel only after re-deriving every stride.** The #12 kernel
  assumed input stride == output stride (true there: attention output
  replaces the input layout). Packed-buffer transformer blocks violate that
  constant, and the fix is a parameter, not an assumption.
- **Per-head launch loops are fine at this scale.** 12 tiny flash launches
  cost ~10 µs each in launch overhead — a fused multi-head kernel (grid dim
  z = head) would save that, but correctness-first landed 10.46 ms against a
  ~40 ms budget-estimate bar; the fusion is a documented next step, not a
  need.
- **GPT-2 attention is non-causal** — an easy pattern-match trap given the
  Llama block (#93) in the same family is causal. Read the mask off the
  statement, not off the architecture name.
