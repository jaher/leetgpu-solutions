# llama-transformer-block — transcript

## Goal

LeetGPU #93 (hard). One Llama-style decoder block: RMSNorm (eps 1e-5, no
bias), GQA (8 query heads, 2 KV heads, head_dim 64), RoPE on Q/K (pairs
(c, c+32) within each head, cos/sin tables provided), CAUSAL attention, and a
SwiGLU FFN (gate/up 1408, down 512). d_model = 512, seq up to 4096 (perf shape
2048). Weights are (out_dim, in_dim) row-major — transposed vs the GPT-2
block's (in, out) — and no biases exist anywhere.

FLOP budget at T = 2048: 7 projections (Q 512×512, K/V 512×128 ×2, O 512×512,
gate/up 512×1408 ×2, down 1408×512) ≈ 13.8 GFLOP + causal attention
(8 heads × 2048² × 64 × 2 × ½) ≈ 2.1 GFLOP ≈ 15.8 GFLOP total.

## Design

The gpt2-block skeleton (#74) with four deltas:

1. **`llama_rmsnorm_kernel`** — block-per-row RMSNorm: mean-square only
   (double partials), `rstd = 1/sqrt(ms/C + eps)`, scale by w, no beta, no
   mean subtraction.
2. **`llama_gemm_tb_kernel`** — the regblock in A·Bᵀ form: weights are
   (N, K) row-major, so the B stage loads `Bs[k][n] = B[n·K + k]` (transposed
   vs #74's `B[k·N + n]`).
3. **`llama_rope_kernel`** — elementwise rotation over (t, head, c) triples:
   `a·cos − b·sin | a·sin + b·cos` for the pair (c, c+32) inside each
   64-wide head.
4. **`llama_attn_kernel`** — the flash kernel with: causal key-loop clamp
   (`n0 <= m`, so tiles past the diagonal are never visited — half the work
   of #74's non-causal version), per-lane `k_idx <= m` guard inside the
   diagonal tile, GQA via `kv_off = (h/4)·64` (Q head h shares KV head h/4),
   and separate q_stride (512) / kv_stride (128) / output stride parameters —
   the #74 stride lesson applied up front this time.

SwiGLU is a standalone elementwise kernel (`silu(gate)·up`) between the two
FFN GEMM groups, matching the fused-moe-swiglu elementwise pattern.

## Development with failures

Three real bugs, in the order found:

1. **RoPE pair pairing across head boundaries (kernel, then reference).**
   The first rope kernel paired `(c, c+32)` across the WHOLE 512-wide row —
   pairing q₂ of head 0 with q₁ of head 1. K (128 wide, 2 heads) hit the
   same bug but its smaller width masked it in the first probe. Fix: head
   base `h·2·half` resets the pair offset per head. Then the T=4 probe still
   failed with identical magnitudes — the HARNESS REFERENCE had the same
   bug (written before the kernel fix hardened the interpretation). Two
   independent implementations of the same misreading agree with each other
   and disagree with the truth; the statement's `[q₁|q₂]` split is per head.
2. **RoPE grid underlaunch.** After fixing the pairing, Q was STILL
   unrotated for most heads: the launch computed `total = T·half` pairs —
   one head's worth — while the kernel's `total_pairs = T·heads·half`. For
   T=4: 128 pairs launched of 1024 needed; only head 0 of token 0 got RoPE.
   K looked correct only because its grid (256 threads) happened to cover
   all 256 of its pairs at T=4. The mismatch hid because the pre-fix debug
   dump read `q` *before* the (absent) rotation — the "pre-RoPE matches"
   observation was the giveaway that rotation never ran.
3. **Causal staging bound is per-warp but staging is block-wide.** The
   diagonal-tile staging used `kn = min(AT_KV, m − n0 + 1)` — a PER-WARP
   bound — but the staging loop indexes by global `threadIdx.x` across all
   128 threads. Warp 0 (m=0, kn=1) staged only row 0; warps 1..3's threads
   started at idx ≥ 32 > kn·d4 and staged nothing, so sK/sV rows 1..3 held
   stale garbage and every row ≥ 1 of every head read wrong keys/V (heads
   with near-zero outputs = V rows never staged). Fix: stage with a
   block-wide bound `m_hi = min(T−1, (blockIdx.x+1)·AT_ROWS − 1)` — the
   highest row in the block — and let the per-lane `k_idx <= m` guard keep
   causality. **When a bound feeds a block-wide loop, it must be
   block-uniform; per-warp quantities can only gate consumption, never
   production.**

Debugging discipline that paid off twice: verify kernel *inputs* (q/k/v
rows against the CPU reference) before suspecting the failing stage; the
attn garbage had two independent upstream causes (rope, staging) and would
have taken much longer to find from the output alone.

## Verification

- `harness/specs/llama-transformer-block.cu`: T=4 (statement shape), T=1,
  offset-x with non-trivial RMSNorm scales (x·4+12), T=256, perf shape
  T=2048 — all PASS against a full CPU double reference (RMSNorm → GQA
  projections → RoPE → causal attention → SwiGLU FFN → residuals).
  Tolerance 2e-3 + 2e-3·|ref| (fp32 chain through 2048-deep GEMMs).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at T = 2048, best of 5:

| variant | time | throughput |
|---|---|---|
| RMSNorm + 7×regblock(A·Bᵀ) GEMM + 8× causal flash-attn | **13.33 ms** | 1.19 TFLOPS effective |

Stage budget: GEMMs ≈ 13.8 GFLOP at ~5.5 TFLOPS ≈ 2.5 ms; causal attention
≈ 2.1 GFLOP (half of #74's per-head work) ≈ 0.5 ms; remainder is norms,
RoPE, SwiGLU, residuals, and the ~30 MB per-call cudaMalloc tax. Same
family range as #74; the fused multi-head grid-z launch remains the
documented next step.

## Teaching pass

- **A statement formula like `[q₁ | q₂] ↦ [q₁cos − q₂sin | q₁sin + q₂cos]`
  is silently ambiguous about the grouping.** "q" means one head, not one
  row — RoPE rotates within each head independently. The failure mode is
  nasty: kernel and reference can share the same misreading and pass
  against each other until a third data point (here, the harness example
  values) breaks the tie. When two implementations agree but both were
  written by you minutes apart, re-read the statement, not the code.
- **Grid sizing must derive from the kernel's own work count, not a
  hand-computed shorthand.** `T·half` vs `T·heads·half` — the K launch
  masked the Q bug because its smaller tensor fit the wrong grid. A grid
  that "works" for one tensor proves nothing about another.
- **Per-warp causality, block-wide staging.** Flash kernels with causal
  masks tempt you to shrink the staging loop per row — but staging is a
  cooperative block operation. Stage the block's UNION of needed rows;
  mask consumption per lane.
- **GQA is a pointer trick, not a kernel change.** Q head h reading KV head
  h/4 is just `kv_off = (h/4)·64` on the packed K/V buffers — no repeat
  pass materializes the 4× expansion, saving 3× the KV smem traffic.

## Round 21 — 3xTF32 tensor flash for the causal GQA attention stage

**Motivation (fresh per-stage timing, /tmp/l21/probe_stage.cu, best-of-5
at T=2048):** the 8-launch CUDA-core flash is 6.055 ms of the 9.002 ms
kernel sum. The seven regblock GEMMs together are 2.75 ms (Q 0.260, K
0.094, V 0.094, O 0.260, gate 0.639, up 0.639, down 0.702) — already
adjudicated in the gated-attention round at 8.4 TFLOPS for this exact
GEMM family; a tensor GEMM rewrite bounds under 10% of the total and
carries the swiglu-mlp-block chain-amplification risk through two
residual adds, so the attention stage is the one tensorizable win.

**Tolerance gate FIRST.** Harness bar 2e-3 + 2e-3·|ref| against a CPU
double reference. Host dot probe (/tmp/l21/probe_tol.cpp) at the
post-RMSNorm+projection input scales: plain tf32 QK at D=64 leaves worst
raw score error 2.9e-3 (sc=1) growing to 1.9e-1 (sc=8) — over the bar
before the softmax acts. 3xTF32 split-precision (hi = tf32(x),
lo = x − hi; C = Ah·Bh + Ah·Bl + Al·Bh) measures 3.8e-7 … 2.4e-5 —
3-4 orders under it. PV uses the same 3x split on (weights, V).

**Geometry — gpt2-block family, not spec-tree.** grid
(ceil(T/32), 4), 512 threads: blockIdx.y is a Q-head PAIR (2y, 2y+1);
both heads of a pair share one KV head ((2y)/4 == (2y+1)/4 == y/2), so
one K/V stage serves the pair. Warp decode: tile = warp>>3 (16-row
half), lh = (warp>>2)&1, role = warp&3. Causal: the key walk runs to
the block-wide union bound m_hi = min(T−1, row0+31) (the round-6
staging lesson: per-warp bounds leave smem rows unstaged); inside a tile
the per-cell mask gk <= gr writes −inf (exp → exactly 0). Out-of-range
rows stage zeros → no store. Partial tiles are therefore exact at EVERY
T — no T%32 gate needed.

**Probe-caught crash classes (two days of debug in one number):**
1. **The first cut used the spec-tree 64-row/64-key geometry with a
   2-window A decode (a_raw[rw][r], rows rb+rw·16) and 2-window PV
   accumulators pvm[rw][df]. Standalone fragment-map tests (32x16
   patches, /tmp/l21/geom_llama.cu, dbg_2win) said every decode was
   EXACT — yet the full kernel produced 100% bad cells. A halving
   experiment (issue only ONE (rw,df) mma call set) was exact per-call;
   the crossed (rw,df) accumulator indexing was the corruption. The
   gpt2 single-window decode (validated 0/8192 at T=64) shipped
   instead — KV traffic doubles vs a 64-row block, but correctness
   first: measured 1.564 ms flash-only at T=2048 either way.
   **Lesson: a multi-window A/B decode that passes every standalone
   fragment-map test can still corrupt in the full kernel through
   accumulator indexing; validate the FULL kernel end-to-end, and prefer
   the already-shipped geometry over a "more efficient" novel one.**
2. **Per-warp causal bounds** (from round 6, re-verified here): the
   staged-row count tn must come from the BLOCK-wide m_hi, never a
   per-warp row.

**Verification.** Kernel probes: 0 bad cells at T=31/33/63/64/65/96/
128/256/511/1023/1024/2048 (sampled rows x all 8 heads, double causal
GQA reference). REAL-chain probe (/tmp/l21/probe_attn_only.cu — shipped
RMSNorm→QKV→RoPE stages feeding the tensor flash, harness input
distribution): 0/2560 cells at T=31/64/256/2048. Harness 5/5 PASS × 3
runs; multiarch sm_90a/sm_100a/sm_121 OK (sm_90/100 keep the CUDA-core
kernels via the factored llama_cuda_core_solve); triton/pytorch PASS
(mojo: pre-existing platform gap — /tmp/p2env/bin/mojo missing, fails
on the unmodified baseline too).

**Result: 12.583 -> 8.388 ms (−33.4%, 1.26 -> 1.89 TFLOPS
effective).** Attention stage 6.055 -> ~1.56 ms (3.9x). Remaining
budget: the regblock GEMMs (2.75 ms, adjudicated), norms/RoPE/SwiGLU
(~0.35 ms), and ~1.5 ms of per-call cudaMalloc/cudaFree overhead
(re-measured post-speedup: the round-8 NEGLIGIBLE verdict was a ratio
against a 12.6 ms wall; at 8.4 ms the ~30 MB alloc cycle is now ~18%
of the wall — but it is the SAME hygiene class as gpt2-block's, left
to the hygiene round). Identified next lever (not taken): the
thread-per-row softmax scan (64 of 512 threads active per tile) — the
same ~half-the-loop-time target documented for spec-tree.

**Teaching pass.**
- **A validated fragment map is necessary but not sufficient.** Every
  standalone decode test passed while the full kernel was 100% wrong;
  the defect was in how per-window accumulators were INDEXED, which no
  fragment map exercises. Full-kernel end-to-end probes against a
  double reference are the only acceptance test.
- **Ship the proven geometry.** The gpt2 32-row/2-head layout was
  already validated end-to-end in round 18; "improving" it to 64-row
  blocks cost a full debug cycle for zero measured gain (KV-traffic
  halving was invisible next to the softmax-bound loop).
- **Hygiene verdicts are ratios, not properties** (re-confirmed): after
  a 1.5x speedup, re-measure every NEGLIGIBLE adjudication.
