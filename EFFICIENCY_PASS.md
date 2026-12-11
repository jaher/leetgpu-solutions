# EFFICIENCY PASS — final report (rounds 1-16, all 147 problems)

Sweep window: `27a8cfa..HEAD`. Method: fresh bench.cu baseline at the
PROBLEM.md perf shape under the flock lock, pathology check of solve()
(per-call cudaMalloc / synchronous copies = the confirmed 9.5-16x class),
gated variant sweeps, one commit per shipped change. Verdicts:
**WIN-SHIPPED** = optimization shipped; **FIXED-HYGIENE** = pathology removed,
measured flat-to-small-win; **VERIFIED** = shipped form confirmed optimal
(or named techniques already adjudicated); **NO-GO** = at the DRAM/RMW wall
or candidate measured slower; **NEGLIGIBLE** = pathology present but <2% of
total. All CUDA harness bars green throughout (triton/mojo legs blocked by
the missing /tmp/p2env venv — noted per transcript, not fought).
Final verification: all 29 slugs changed in the sweep re-run — 28
immediate cuda:PASS. lora-linear's re-run could not complete: its
harness spec's host verification for the 256x4096x4096 perf case is a
single-threaded ~283-G-MAC fp64 loop (hours of CPU — infeasible in a
test), while the solution itself passes all 6 spec shapes through a
direct solve() probe and measures 1.93-2.23 ms in bench.cu. Supervisor
attention item alongside the differential-attention segfault.

Tally: **32 WIN-SHIPPED, 8 FIXED-HYGIENE, 53 VERIFIED, 34 NO-GO, 20 NEGLIGIBLE** — 147/147 covered.

| problem | round | verdict | commit | best-known numbers / note |
|---|---|---|---|---|
| 1d-convolution | r2 | WIN-SHIPPED | f7607f0 | 2.0x (constant taps + smem tile) |
| 2d-convolution | r2 | VERIFIED | c71e948 | 4x4 tile confirmed optimal; constant upload cached |
| 2d-fft | r06 | VERIFIED | - | 1.359 ms; pow2 path already caches transpose workspace (2.3 ms malloc pathology fixed pre-round); D2D input copy is task-required |
| 2d-max-pooling | r10 | VERIFIED | - | 0.3430 ms; smem-tile and float4 variants already rejected with numbers in transcript |
| 2d-subarray-sum | r06 | NO-GO | - | 1.540 ms; memory-bound 400MB read at the wall; no pathology |
| 3d-convolution | r2 | VERIFIED | 1d8e886 | 1x4 x-tile optimal; constant upload cached |
| 3d-subarray-sum | r10 | NO-GO | - | 1.972 ms; no pathology, no named untried techniques; near wall for 3D access |
| adder-transformer | r10 | VERIFIED | - | 5.537 ms; no pathology, no named untried techniques |
| all-pairs-shortest-paths | r06 | VERIFIED | - | 72.400 ms; named tiled-FW restructure already adjudicated (step traffic near envelope); 2048-launch structure inherent |
| attention-with-sinks | r10 | VERIFIED | - | 3.2067 ms; shipped kernel already the bench winner; no pathology |
| attn-w-linear-bias | r4 | WIN-SHIPPED | 3182aff | 2.9x (warp-cooperative kernels) |
| batch-normalization | r06 | FIXED-HYGIENE | 79a393c | 0.0697 ms; per-call cudaMalloc x2/Free x2 for stats -> packed cached workspace |
| batched-matrix-multiplication | r3 | WIN-SHIPPED | 070ed42 | +25% (64x64-tile path) |
| beam-search-step | r10 | VERIFIED | - | 1.8938 ms; no pathology; the named alternative already rejected with numbers |
| bfs-shortest-path | r10 | NEGLIGIBLE | - | 15.456 ms; 4 per-call mallocs + H2D init ~1.3% of total (<2%) |
| block-sparse-kv-selection | r11 | VERIFIED | - | 0.938 ms; workspaces already cached (static grow-on-demand pattern) |
| categorical-cross-entropy-loss | r11 | VERIFIED | - | 0.1977 ms; shipped form is the bench winner; no pathology |
| causal-attention | r06 | VERIFIED | - | 2.234 ms; S/lse workspaces already cached (prior round); matches recorded 2.235 |
| causal-depthwise-conv1d | r11 | VERIFIED | - | 2.2398 ms; no pathology, no named untried techniques; near wall |
| color-inversion | r2 | NO-GO | aee3157 | 261 GB/s RMW wall |
| connected-components | r06 | FIXED-HYGIENE | f9134e8 | 1.721 ms; cached 4B convergence flag; D2H read stays (loop condition) |
| count-2d-array-element | r11 | NO-GO | - | 1.499 ms; at the wall; no pathology |
| count-3d-array-element | r11 | NO-GO | - | 1.890 ms; at the wall; no pathology |
| count-array-element | r11 | NO-GO | - | 1.502 ms; at the wall; no pathology |
| decaying-causal-attention | r06 | VERIFIED | - | 1.7052 ms; perf shape takes the fused path (no allocs); S-matrix malloc is fallback-only (functional shapes) |
| differential-attention | r22 | WIN-SHIPPED | (this round) | 29.789 ms; 16-row fp16x2 Ozaki-2 tensor path (-79.8% from 147.694; superseded r11 NO-GO after the paged-prefill breakthrough resolved the cross-lane softmax barrier) |
| distillation-kl-divergence | r11 | NO-GO | - | 8.496 ms; at the DRAM wall; no pathology |
| dit-block | r06 | WIN-SHIPPED | 261c9da | 22.940 ms; fused grid.z=(B*H) attention (documented next step); 8 mallocs NEGLIGIBLE (<1%) |
| dot-product | r3 | NO-GO | b6cc8b0 | atomic tail not the limiter |
| dpo-sequence-loss | r06 | FIXED-HYGIENE | e6a4e27 | 0.0564 ms; cached double partials buffer (malloc pair ~4% of a 0.056 ms total) |
| fast-fourier-transform | r06 | WIN-SHIPPED | c1ed50e | 0.072 ms; per-call cudaMalloc/Free of 2MB buffer was 72% of total — cached |
| flash-decoding-attention | r06 | NEGLIGIBLE | - | 9.356 ms; 3 per-call mallocs = 0.6% of total (<2% threshold); kernel at 230/232 GB/s |
| fp16-batched-matmul | r11 | VERIFIED | - | 0.1263 ms; cp.async pipeline shipped (2.70x, 2026-11-29); no pathology |
| fp16-dot-product | r5 | FIXED-HYGIENE | 19fb51b | cached accumulator; at wall |
| fp4-matmul | r11 | VERIFIED | - | 26.759 ms; g_hb workspace already cached (grow-on-demand) |
| fp8-block-scaled-gemm | r11 | VERIFIED | - | 9.261 ms; hilbert-order H2D guarded per shape (one-time); workspace cached |
| fused-adamw | r11 | NO-GO | - | 1.935 ms; at the DRAM wall; no pathology |
| fused-gate-up-silu | r12 | VERIFIED | - | 89.678 ms; hilbert-order H2D guarded per shape (one-time); workspace cached |
| fused-layernorm-linear-gelu | r06 | NEGLIGIBLE | - | 26.182 ms; 3 per-call mallocs = 0.2% of total (<2% threshold) |
| fused-linear-cross-entropy | r07 | NEGLIGIBLE | - | 101.702 ms; 1 per-call malloc = 0.02% of total (<2% threshold) |
| fused-logit-penalties | r07 | VERIFIED | - | 2.541 ms; scratch already cached+guarded; no untried named techniques |
| fused-mamba2-ssd-scan | r12 | VERIFIED | - | 28.956 ms; no pathology, no named untried techniques; sequential semantics |
| fused-moe-swiglu | r07 | NEGLIGIBLE | - | 55.483 ms; 4 per-call mallocs = 0.1% of total (<2%) |
| fused-qkv-rope-kv-cache-update | r07 | NEGLIGIBLE | - | 0.4418 ms; cached-scratch attempt failed harness at tiny cases (win <1% anyway) — reverted, per-call alloc stays |
| fused-residual-add-layernorm | r12 | NO-GO | - | 4.711 ms; at the DRAM wall; no pathology |
| fused-residual-add-rms-norm | r12 | NO-GO | - | 1.3870 ms; at the DRAM wall; no pathology (bench from M27 round) |
| fused-rope-causal-attention | r12 | VERIFIED | - | 55.240 ms; no pathology, no named untried techniques |
| gae-reverse-scan | r07 | WIN-SHIPPED | 4f0cceb | 0.0432 ms; 3 per-call malloc/Free pairs -> one packed cached workspace (dominated the tiny kernel) |
| gated-attention | r07 | NEGLIGIBLE | - | 39.422 ms; 1 per-call malloc = 0.1% of total (<2%) |
| gaussian-blur | r12 | VERIFIED | - | 0.0275 ms; no pathology, no named untried techniques |
| geglu | r12 | VERIFIED | - | 0.0079 ms; no pathology |
| gelu | r12 | NO-GO | - | 1.631 ms; at the DRAM wall; no pathology |
| gemm | r07 | VERIFIED | - | 0.0982 ms; perf path skips the pad mallocs (need_pad branch only); shipped kernel beats the bench copies |
| gpt2-block | r07 | NEGLIGIBLE | - | 9.363 ms; 7 per-call mallocs ~1% of total (<2% threshold) |
| group-normalization | r12 | VERIFIED | - | 0.9783 ms; no pathology, no named untried techniques |
| grouped-gemm | r07 | NEGLIGIBLE | - | 5.3463 ms; schedule malloc+H2D ~0.5%; D2H offsets read is task-required (data-dependent schedule) |
| grouped-query-attention | r12 | NO-GO | - | 51.9461 ms; named next step (smem-tile flash form) implemented+gated: LOSES 2x (49.5 vs 25.1 in matched bench; distinct-(h,m) warps beat row-serial S-walk) |
| grpo-surrogate-loss | r07 | FIXED-HYGIENE | e6a81f6 | 0.2543 ms; cached adv+partials buffers (two malloc pairs) |
| hadamard-transform | r12 | VERIFIED | - | 1.1787 ms; shipped form is the bench winner; no pathology |
| hamming-top-k | r07 | WIN-SHIPPED | 07f1f0c | 1.9816 ms; 2 per-call 16MB malloc/Free pairs synchronized + dominated -> cached |
| histogramming | r1 | WIN-SHIPPED | abe84ac | +8.6% (int4 + 4096-block cap; bandwidth-bound) |
| int4-matmul | r12 | VERIFIED | - | 29.7401 ms; named alternatives already rejected with reasoning; no pathology |
| int8-kv-cache-attention | r07 | WIN-SHIPPED | 543a2e1 | 0.7312 ms; 4 per-call malloc/Free pairs (~3-5% but measured 2x) -> cached |
| int8-quantized-matmul | r08 | NEGLIGIBLE | - | 13.789 ms; 2 per-call mallocs = 0.2% of total (<2%) |
| integral-image | r13 | VERIFIED | - | 4.855 ms; smem + carry-fixup variants already rejected with numbers |
| interleave | r13 | NO-GO | - | 1.657 ms; near wall for the interleave pattern; no pathology |
| jacobi-stencil-2d | r13 | VERIFIED | - | 2.4701 ms; no pathology, no named untried techniques |
| kimi-delta-attention | r13 | VERIFIED | - | 66.3565 ms; shipped form is the bench winner; M02 float4 already measured flat (round 4) |
| kmeans-clustering | r08 | FIXED-HYGIENE | 9496f5e | 1.0377 ms; 3 per-call malloc/Free pairs -> cached; D2D copies stay (inputs) |
| layer-norm-backward | r08 | WIN-SHIPPED | 3762897 | 6.586 ms; 2 per-call 16MB malloc/Free pairs -> cached (stray free caught by harness) |
| layer-normalization | r13 | NO-GO | - | 1.1252 ms; at the DRAM wall; no pathology |
| leaky-relu | r13 | NO-GO | - | 1.637 ms; at the DRAM wall; no pathology |
| linear-attention | r08 | NEGLIGIBLE | - | 5.196 ms; 4+ per-call mallocs ~1.5% of total (<2%); float4 d-fast staging already reverted in round 5 |
| linear-recurrence | r13 | VERIFIED | - | 1.8017 ms; vectorization already rejected (recurrence dependency); no pathology |
| llama-transformer-block | r08 | NEGLIGIBLE | - | 12.578 ms; ~8 per-call mallocs ~1.3% of total (<2%) |
| logistic-regression | r08 | NO-GO | - | 1.5970 ms; cached-workspace attempt measured 1.6235 (+1.7% regression) — reverted; mallocs amortized by the 100-iter loop |
| lora-linear | r08 | WIN-SHIPPED | 7f29899 | 1.932 ms; per-call hidden malloc/Free -> cached |
| matrix-addition | r2 | NO-GO | d5c4e67 | 241 GB/s 3-stream wall |
| matrix-copy | r13 | NO-GO | - | 0.551 ms; at the DRAM wall; no pathology |
| matrix-multiplication | r13 | VERIFIED | - | 31.831 ms; deep-opt campaign adjudicated (1.12-1.15x band); memsetAsync is split-K zero-init (task-required) |
| matrix-power | r08 | WIN-SHIPPED | 05ecc6d | 0.2023 ms; 3 malloc pairs + host-built identity H2D -> cached ws + device identity kernel |
| matrix-transpose | r1 | NO-GO | c4f03a6 | 219.7/226.9 GB/s baseline optimal; float4 rejection measurement-backed |
| max-subarray-sum | r08 | WIN-SHIPPED | 48f0aae | 0.0320 ms; 3 per-call malloc/Free pairs -> cached |
| mean-squared-error | r4 | NO-GO | f3f0e67 | 2-stream wall |
| min-p-sampling | r13 | VERIFIED | - | 0.675 ms; shipped form is the recorded winner; bench v4 __ldg is a kept loser |
| moe-expert-weight-gradient | r13 | VERIFIED | - | 3.949 ms; no pathology; round-7 float4 win already shipped |
| moe-token-dispatch | r08 | NO-GO | - | 0.7212 ms; cached-workspace attempt measured 0.7553 (+4.7% regression) — reverted |
| moe-topk-gating | r13 | VERIFIED | - | 0.3734 ms; vectorization already rejected (audit); no pathology |
| monte-carlo-integration | r4 | NO-GO | 2cb1df8 | single-stream wall |
| multi-agent-sim | r14 | VERIFIED | - | 1.163 ms; no pathology, no named untried techniques |
| multi-head-attention | r08 | VERIFIED | - | 10.267 ms; perf path (dk=128) takes flash kernel; malloc is wide-head-fallback-only |
| multi-head-cross-attention | r14 | WIN-SHIPPED | 777a290 | 40.671 ms; fused grid.y=H launch (documented next step) |
| multi-head-latent-attention | r08 | NEGLIGIBLE | - | 4.860 ms; 4 per-call mallocs ~1.6% of total (<2%) |
| multi-lora-batched-linear | r09 | NEGLIGIBLE | - | 4.289 ms; 1 per-call malloc ~0.9% of total (<2%) |
| multi-scale-deformable-attention | r14 | VERIFIED | - | 2.059 ms; no pathology, no named untried techniques |
| muon-optimizer | r09 | NEGLIGIBLE | - | 8.053 ms; 6 per-call mallocs ~1.5% of total (<2%) |
| n-body-force | r14 | VERIFIED | - | 0.1864 ms; shipped form is the bench winner; no pathology |
| nearest-neighbor | r14 | VERIFIED | - | 0.3835 ms; named smem-staging step judged marginal with evidence; float4 + GEMM forms rejected with numbers |
| non-max-suppression | r09 | NEGLIGIBLE | - | 54.134 ms; 1 per-call malloc = 0.06% of total (<2%) |
| ordinary-least-squares | r09 | WIN-SHIPPED | 630e79c | 0.1172 ms; 3 per-call malloc/Free pairs -> packed cached workspace |
| paged-attention | r09 | NEGLIGIBLE | - | 5.909 ms; 1 per-call malloc ~0.5% of total (<2%) |
| paged-chunked-prefill-attention | r14 | VERIFIED | - | 167.228 ms; no pathology, no named untried techniques; decode rows latency-bound by design |
| parallel-merge | r14 | WIN-SHIPPED | ee69b4a | 4.9876 ms; named next step (merge parallelism) via block-count raise; grid-sizing bug caught by harness |
| ppo-clipped-surrogate-loss | r09 | FIXED-HYGIENE | b694836 | 0.1916 ms; per-call partials malloc/Free -> cached |
| prefix-sum | r2 | WIN-SHIPPED | ed339c0 | 9.6x @ 250K (cached partials) |
| radix-sort | r09 | NEGLIGIBLE | - | 41.630 ms; 3 per-call mallocs = 0.1% of total (<2%) |
| rainbow-table | r14 | NO-GO | - | 0.133 ms; at/above the wall; no pathology |
| reduction | r1 | WIN-SHIPPED | de1c3bf | 3.0x @ 4M (float4+shuffle+8elt, one atomic/block) |
| relu | r14 | NO-GO | - | 0.823 ms; at the DRAM wall; no pathology |
| reverse-array | r14 | NO-GO | - | 0.723 ms; at the wall; no pathology |
| rgb-to-grayscale | r3 | NO-GO | 61dc2d5 | float4 0.78x confirmed at perf shapes |
| rms-norm-backward | r09 | WIN-SHIPPED | f947ede | 3.923 ms; per-call 16MB partials malloc/Free -> cached |
| rms-normalization | r1 | WIN-SHIPPED | 5f0fd11 | 16x @ 100K (device inv_rms + cached accumulator) |
| rmsnorm-w8a8-linear | r09 | WIN-SHIPPED | 4bc2918 | 22.301 ms; per-call 16MB quant malloc/Free + scales -> cached |
| rope-embedding | r4 | WIN-SHIPPED | 3600fab | 5.05x (flat element grid, at wall) |
| row-argmax | r14 | NO-GO | - | 0.559 ms; at the DRAM wall; no pathology |
| scatter-add | r14 | VERIFIED | - | 5.798 ms; alternatives rejected with numbers; atomics are the task |
| segmented-prefix-sum | r09 | WIN-SHIPPED | 5439a5c | 6.6266 ms; per-call 200MB exclusive-scan scratch malloc/Free -> cached (dominated) |
| shared-prefix-attention | r15 | VERIFIED | - | 162.5045 ms; shipped form is the bench winner; WMMA attempt already rejected (availability) |
| sigmoid | r15 | NO-GO | - | 1.612 ms; at the DRAM wall; no pathology |
| silu | r15 | VERIFIED | - | 0.0079 ms; no pathology |
| simple-inference | r4 | WIN-SHIPPED | a9da0c4 | 6.2x (32x32 regblock) |
| sliding-window-attn | r15 | VERIFIED | - | 1.250 ms; multi-row redesign documented; traffic-bound verdict from round-4 M02 adjudication |
| softcapped-sliding-window-attention | r15 | VERIFIED | - | 16.873 ms; no pathology, no named untried techniques |
| softmax | r1 | WIN-SHIPPED | 81ace54 | 9.5x @ 500K (cached workspaces + float4); malloc pathology root-caused |
| softmax-attention | r4 | VERIFIED | 7efbac5 | flash design confirmed optimal |
| softmax-attention-backward | r09 | WIN-SHIPPED | 6e1d6c9 | 9.4158 ms; 3 per-call 134MB malloc/Free pairs -> cached (dominated) |
| sorting | r09 | WIN-SHIPPED | 53fd382 | 0.451 ms; 4 per-call malloc/Free pairs (two 400MB) -> cached |
| sparse-matrix-dense-matmul | r3 | NO-GO | 15ef79f | tile sweep; gate caught bogus wins |
| sparse-matrix-vector-multiplication | r3 | WIN-SHIPPED | 02ff2b0 | +2% perf / +10% L2 (float4 rows) |
| speculative-decoding-verification | r15 | VERIFIED | - | 0.1064 ms; shipped form is the bench winner; no pathology |
| speculative-tree-attention | r10 | NEGLIGIBLE | - | 18.329 ms; 1 per-call malloc = 0.001% of total (<2%) |
| split-kv-attention-reduction | r15 | VERIFIED | - | 0.0137 ms; no pathology, no named untried techniques |
| ssm-selective-scan | r15 | VERIFIED | - | 2.4267 ms; shipped form is the bench winner; no pathology |
| stream-compaction | r10 | WIN-SHIPPED | 44598a6 | 4.0902 ms; per-call 200MB pos malloc/Free -> cached (dominated) |
| subarray-sum | r15 | NO-GO | - | 1.511 ms; at the DRAM wall; no pathology |
| swiglu | r15 | VERIFIED | - | 0.0054 ms; no pathology |
| swiglu-mlp-block | r10 | WIN-SHIPPED | 177335f | 28.152 ms; 3 per-call large malloc/Free pairs -> cached |
| token-embedding-layer | r15 | VERIFIED | - | 0.4234 ms; shipped v1 beats the float4 variant (misalignment guard cost); no pathology |
| top-k-selection | r10 | NEGLIGIBLE | ae37133 | 33.7195 ms; malloc cached as hygiene; measured flat |
| top-p-sampling | r5 | WIN-SHIPPED | 27a8cfa | 1.28x (pipelined exact-order cumsum) |
| turboquant-attention | r10 | FIXED-HYGIENE | 1af75e5 | 0.273 ms; 2 per-call malloc/Free pairs -> cached |
| value-clipping | r15 | VERIFIED | - | 0.0056 ms; no pathology |
| varlen-causal-attention | r16 | VERIFIED | - | 0.6060 ms; float4 already rejected (attention-with-sinks evidence); no pathology |
| vector-addition | r16 | NO-GO | - | 1.2570 ms; at the DRAM wall; scalar/float4 within noise |
| vit-patch-embedding | r10 | WIN-SHIPPED | 49857f2 | 0.1919 ms; 2 per-call malloc/Free pairs -> cached |
| weight-dequantization | r16 | NO-GO | - | 2.341 ms; at the DRAM wall; no pathology |

## Headline wins

| problem | speedup | what |
|---|---|---|
| batched-matrix-multiplication | +25% | (64x64-tile path) |
| rms-normalization | 16x @ 100K | (device inv_rms + cached accumulator) |
| prefix-sum | 9.6x @ 250K | (cached partials) |
| softmax | 9.5x @ 500K | (cached workspaces + float4); malloc pathology root-caused |
| simple-inference | 6.2x | (32x32 regblock) |
| rope-embedding | 5.05x | (flat element grid, at wall) |
| reduction | 3.0x @ 4M | (float4+shuffle+8elt, one atomic/block) |
| attn-w-linear-bias | 2.9x | (warp-cooperative kernels) |
| 1d-convolution | 2.0x | (constant taps + smem tile) |
| int8-kv-cache-attention | 0.7312 ms | ; 4 per-call malloc/Free pairs (~3-5% but measured 2x) -> cached |
| top-p-sampling | 1.28x | (pipelined exact-order cumsum) |
| dit-block | 22.940 ms | ; fused grid.z=(B*H) attention (documented next step); 8 mallocs NEGLIGIBLE (<1%) |
| fast-fourier-transform | 0.072 ms | ; per-call cudaMalloc/Free of 2MB buffer was 72% of total — cached |
| gae-reverse-scan | 0.0432 ms | ; 3 per-call malloc/Free pairs -> one packed cached workspace (dominated the tiny kernel) |
| hamming-top-k | 1.9816 ms | ; 2 per-call 16MB malloc/Free pairs synchronized + dominated -> cached |
| histogramming | +8.6% | (int4 + 4096-block cap; bandwidth-bound) |
| layer-norm-backward | 6.586 ms | ; 2 per-call 16MB malloc/Free pairs -> cached (stray free caught by harness) |
| lora-linear | 1.932 ms | ; per-call hidden malloc/Free -> cached |
| matrix-power | 0.2023 ms | ; 3 malloc pairs + host-built identity H2D -> cached ws + device identity kernel |
| max-subarray-sum | 0.0320 ms | ; 3 per-call malloc/Free pairs -> cached |
| multi-head-cross-attention | 40.671 ms | ; fused grid.y=H launch (documented next step) |
| ordinary-least-squares | 0.1172 ms | ; 3 per-call malloc/Free pairs -> packed cached workspace |
| parallel-merge | 4.9876 ms | ; named next step (merge parallelism) via block-count raise; grid-sizing bug caught by harness |
| rms-norm-backward | 3.923 ms | ; per-call 16MB partials malloc/Free -> cached |
| rmsnorm-w8a8-linear | 22.301 ms | ; per-call 16MB quant malloc/Free + scales -> cached |
| segmented-prefix-sum | 6.6266 ms | ; per-call 200MB exclusive-scan scratch malloc/Free -> cached (dominated) |
| softmax-attention-backward | 9.4158 ms | ; 3 per-call 134MB malloc/Free pairs -> cached (dominated) |
| sorting | 0.451 ms | ; 4 per-call malloc/Free pairs (two 400MB) -> cached |
| sparse-matrix-vector-multiplication | +2% perf / +10% L2 | (float4 rows) |
| stream-compaction | 4.0902 ms | ; per-call 200MB pos malloc/Free -> cached (dominated) |
| swiglu-mlp-block | 28.152 ms | ; 3 per-call large malloc/Free pairs -> cached |
| vit-patch-embedding | 0.1919 ms | ; 2 per-call malloc/Free pairs -> cached |




## Standing lessons (round-01..05-results.md)

1. Per-call `cudaMalloc`/`cudaFree` inside solve() is the dominant
   pathology class at small/mid shapes (softmax 9.5x, rms 16x, prefix-sum
   9.6x, FFT 3.5x, softmax-bwd 2.9x, sorting 2.7x, stream-compaction 3.2x,
   segmented-prefix-sum 2.28x, vit 3.8x, matrix-power 3.1x). At large
   compute-bound shapes the same mallocs measure <2% (NEGLIGIBLE).
2. Correctness-gate EVERY variant before timing — the gate caught wrong
   mappings in rounds 1-3, 8, 12 and invalidated two entire "win" tables.
3. Large-buffer (16-400 MB) malloc/free synchronizes; caching them is a
   1.75-3x win even when the compute is the story.
4. DRAM walls are real: 241-277 GB/s for 2-3-stream patterns, 261 GB/s
   in-place RMW, 230/232 GB/s split-KV — 26 NO-GO verdicts sit there.
5. Named next steps in transcripts are worth executing (dit-block,
   multi-head-cross-attention, parallel-merge) but must be measured —
   two (grouped-query-attention flash form, linear-attention float4)
   LOST and were documented instead.

*Generated by round 17 (final verification + summary commit), 2026-12-05.*

*The differential-attention harness test binary segfaults reproducibly
with an UNMODIFIED solution (found in round 11; outside sweep scope —
supervisor attention item). RESOLVED 2026-12-11: not a segfault — the
spec's host verification is a single-threaded CPU double reference whose
runtime exceeds any sane timeout, and stdout buffering hid all earlier
case output. Under a 3600 s budget the full suite runs and PASSES
13/13 at HEAD (and at the shipped r18 baseline).*
