# leetgpu-solutions

CUDA solutions to all 147 LeetGPU challenges (https://leetgpu.com/challenges).

- Hardware: NVIDIA GB10 (sm_121), CUDA 13.0, verified locally before each commit.
- Layout: `solutions/<slug>/solution.cu` per problem, shared
  `harness/` (build + correctness check against a CPU reference on GB10),
  progress table below.
- Slugs follow the challenge list; mapping to the upstream repo's numbered
  directories is noted in each solution dir when non-obvious.
- Phase 2: each problem is additionally re-implemented in Triton
  (`triton.py`), pure PyTorch (`pytorch.py`), and Modular Mojo
  (`mojo.py` + `<slug_underscored>.mojo`), verified on the GB10 via
  `python3 harness/test_phase2.py {triton,pytorch,mojo} <slug>` with
  per-language transcripts and the three status columns at right.
- Per-exercise test suite (run inside the container where /tmp/p2env
  lives): `tests/run_exercise.sh <slug>` verifies an exercise in every
  implemented language in one command; `tests/run_all_exercises.sh`
  does that for every solved exercise.

## Progress

| # | Problem | Difficulty | Slug | Status | GB10 (sm_121, measured) | sm_90 (H100/H200, compile-only) | sm_100 (B200, compile-only) | Triton | PyTorch | Mojo |
|---|---------|------------|------|--------|------------------|-------------------|----------------|--------|---------|------|
| 1 | Vector Addition | Easy | vector-addition | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 2 | Matrix Multiplication | Easy | matrix-multiplication | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 3 | Matrix Transpose | Easy | matrix-transpose | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 4 | Reduction | Medium | reduction | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 5 | Softmax | Medium | softmax | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 6 | Softmax Attention | Medium | softmax-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 7 | Color Inversion | Easy | color-inversion | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 8 | Matrix Addition | Easy | matrix-addition | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 9 | 1D Convolution | Easy | 1d-convolution | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 10 | 2D Convolution | Medium | 2d-convolution | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 11 | 3D Convolution | Medium | 3d-convolution | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 12 | Multi-Head Attention | Hard | multi-head-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 13 | Histogramming | Medium | histogramming | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 14 | Multi-Agent Simulation | Hard | multi-agent-sim | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 15 | Sorting | Hard | sorting | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 16 | Prefix Sum | Medium | prefix-sum | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 17 | Dot Product | Medium | dot-product | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 18 | Sparse Matrix-Vector Multiplication | Medium | sparse-matrix-vector-multiplication | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 19 | Reverse Array | Easy | reverse-array | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 20 | K-Means Clustering | Hard | kmeans-clustering | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 21 | ReLU | Easy | relu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 22 | GEMM | Medium | gemm | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 23 | Leaky ReLU | Easy | leaky-relu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 24 | Rainbow Table | Easy | rainbow-table | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 25 | Categorical Cross Entropy Loss | Medium | categorical-cross-entropy-loss | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 26 | Multi-Head Cross-Attention | Hard | multi-head-cross-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 27 | Mean Squared Error | Medium | mean-squared-error | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 28 | Gaussian Blur | Medium | gaussian-blur | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 29 | Top K Selection | Medium | top-k-selection | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 30 | Batched Matrix Multiplication | Medium | batched-matrix-multiplication | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 31 | Matrix Copy | Easy | matrix-copy | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 32 | INT8 Quantized MatMul | Medium | int8-quantized-matmul | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 33 | Ordinary Least Squares | Medium | ordinary-least-squares | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 34 | Logistic Regression | Medium | logistic-regression | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 35 | Monte Carlo Integration | Medium | monte-carlo-integration | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 36 | Radix Sort | Hard | radix-sort | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 37 | Matrix Power | Medium | matrix-power | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 38 | Nearest Neighbor | Medium | nearest-neighbor | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 39 | Fast Fourier Transform | Hard | fast-fourier-transform | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 40 | Batch Normalization | Medium | batch-normalization | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 41 | Simple Inference | Easy | simple-inference | done-verified (CUDA-equivalent; site submission is PyTorch track) | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 42 | 2D Max Pooling | Medium | 2d-max-pooling | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 43 | Count Array Element | Medium | count-array-element | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 44 | Count 2D Array Element | Medium | count-2d-array-element | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 45 | Count 3D Array Element | Medium | count-3d-array-element | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 46 | BFS Shortest Path | Hard | bfs-shortest-path | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 47 | Subarray Sum | Medium | subarray-sum | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 48 | 2D Subarray Sum | Medium | 2d-subarray-sum | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 49 | 3D Subarray Sum | Medium | 3d-subarray-sum | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 50 | RMS Normalization | Medium | rms-normalization | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 51 | Max Subarray Sum | Medium | max-subarray-sum | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 52 | Sigmoid Linear Unit (SiLU) | Easy | silu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 53 | Causal Self-Attention | Hard | causal-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 54 | Swish-Gated Linear Unit (SwiGLU) | Easy | swiglu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 55 | Attention with Linear Biases | Medium | attn-w-linear-bias | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 56 | Linear Self-Attention | Hard | linear-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 57 | FP16 Batched Matrix Multiplication | Medium | fp16-batched-matmul | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 58 | FP16 Dot Product | Medium | fp16-dot-product | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 59 | Sliding Window Self-Attention | Hard | sliding-window-attn | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 60 | Top-p Sampling | Medium | top-p-sampling | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 61 | Rotary Positional Embedding | Medium | rope-embedding | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 62 | Value Clipping | Easy | value-clipping | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 63 | Interleave Arrays | Easy | interleave | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 64 | Weight Dequantization | Medium | weight-dequantization | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 65 | Gaussian Error Gated Linear Unit (GEGLU) | Easy | geglu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 66 | RGB to Grayscale | Easy | rgb-to-grayscale | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 67 | MoE Top-K Gating | Medium | moe-topk-gating | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 68 | Sigmoid Activation | Easy | sigmoid | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 69 | 2D Jacobi Stencil | Medium | jacobi-stencil-2d | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 70 | Segmented Exclusive Prefix Sum | Medium | segmented-prefix-sum | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 71 | Parallel Merge | Medium | parallel-merge | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 72 | Stream Compaction | Medium | stream-compaction | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 73 | All-Pairs Shortest Paths | Hard | all-pairs-shortest-paths | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 74 | GPT-2 Transformer Block | Hard | gpt2-block | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 75 | Sparse Matrix-Dense Matrix Multiplication | Medium | sparse-matrix-dense-matmul | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 76 | Adder Transformer Inference | Medium | adder-transformer | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 77 | Integral Image | Medium | integral-image | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 78 | 2D FFT | Medium | 2d-fft | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 79 | Connected Components | Medium | connected-components | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 80 | Grouped Query Attention | Medium | grouped-query-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 81 | INT4 Weight-Only Quantized MatMul | Medium | int4-matmul | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 82 | Linear Recurrence | Medium | linear-recurrence | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 83 | Fused Residual Add and RMS Norm | Medium | fused-residual-add-rms-norm | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 84 | SwiGLU MLP Block | Medium | swiglu-mlp-block | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 85 | LoRA Linear | Medium | lora-linear | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 86 | Paged KV-Cache Attention | Medium | paged-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 87 | Speculative Decoding Verification | Medium | speculative-decoding-verification | done-verified | PASS (11 cases) | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 88 | Shared-Prefix Cascade Attention | Medium | shared-prefix-attention | done-verified | PASS (10 cases), 162 ms perf | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 89 | NVFP4 Matrix Multiplication | Hard | fp4-matmul | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 90 | Causal Depthwise Conv1d | Medium | causal-depthwise-conv1d | done-verified | PASS (11 cases), 238 GB/s | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 91 | MoE Token Dispatch | Medium | moe-token-dispatch | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 92 | Decaying Causal Attention | Medium | decaying-causal-attention | done-verified | PASS (11 cases), 1.70 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 93 | Llama Transformer Block | Hard | llama-transformer-block | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 94 | SSM Selective Scan | Medium | ssm-selective-scan | done-verified | PASS (11 cases), 2.52 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 95 | TurboQuant KV Cache Attention | Hard | turboquant-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 96 | INT8 KV-Cache Attention | Medium | int8-kv-cache-attention | done-verified | PASS (11 cases), 0.39 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 97 | (upstream 97 — none) | | | | | sm_90 ok | sm_100 ok |
| 98 | Beam Search Step | Medium | beam-search-step | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 99 | Grouped GEMM | Medium | grouped-gemm | done-verified | PASS (10 cases), 6437 GFLOPS | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 101 | N-body Gravitational Force | Medium | n-body-force | done-verified | PASS (11 cases), 0.19 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 102 | Variable-Length Causal Attention | Medium | varlen-causal-attention | done-verified | PASS (10 cases), 0.57 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 103 | Hadamard Transform | Medium | hadamard-transform | done-verified | PASS (11 cases), 1.19 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 104 | Min-P Sampling | Medium | min-p-sampling | done-verified | PASS (11 cases), 243 GB/s | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 105 | Group Normalization | Medium | group-normalization | done-verified | PASS (10 cases), 228 GB/s | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 106 | Token Embedding Layer | Medium | token-embedding-layer | done-verified | PASS (7 cases), 0.44 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 107 | PPO Clipped Surrogate Loss | Medium | ppo-clipped-surrogate-loss | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 108 | DPO Sequence Loss | Medium | dpo-sequence-loss | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 109 | GRPO Surrogate Loss | Medium | grpo-surrogate-loss | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 110 | Parallel Reverse Scan (GAE) | Medium | gae-reverse-scan | done-verified | PASS (14 cases), 0.035 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 111 | Softmax Attention Backward | Medium | softmax-attention-backward | done-verified | PASS (9 cases), 9.68 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 112 | Attention with Sinks | Medium | attention-with-sinks | done-verified | PASS (10 cases), 3.40 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 113 | Layer Normalization | Medium | layer-normalization | done-verified | PASS (8 cases), 232 GB/s | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 114 | Multi-Head Latent Attention Decode | Hard | multi-head-latent-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 115 | Fused QKV Projection with RoPE and KV Cache Update | Medium | fused-qkv-rope-kv-cache-update | done-verified | PASS (11 cases), 0.47 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 116 | Diffusion Transformer Block | Hard | dit-block | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 117 | Non-Maximum Suppression | Hard | non-max-suppression | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 118 | Vision Transformer Patch Embedding | Medium | vit-patch-embedding | done-verified | PASS (11 cases), 3.07 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 119 | Block-Sparse KV Selection Attention | Hard | block-sparse-kv-selection | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 120 | Kimi Delta Attention | Medium | kimi-delta-attention | done-verified | PASS (11 cases), 66.3 ms | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 121 | Fused Logit Penalties | Medium | fused-logit-penalties | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 122 | Hamming Top-K Search | Medium | hamming-top-k | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 123 | Multi-Scale Deformable Attention | Hard | multi-scale-deformable-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 124 | GELU Activation | Easy | gelu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 125 | Scatter Add | Medium | scatter-add | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 126 | Row-wise Argmax | Medium | row-argmax | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 127 | Fused AdamW | Medium | fused-adamw | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 128 | Split-KV Attention Reduction | Medium | split-kv-attention-reduction | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 129 | Fused Linear Cross Entropy | Hard | fused-linear-cross-entropy | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 130 | Fused MoE SwiGLU Layer | Hard | fused-moe-swiglu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 131 | Fused LayerNorm Linear GELU | Medium | fused-layernorm-linear-gelu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 132 | Speculative Tree Attention | Hard | speculative-tree-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 133 | Multi-LoRA Batched Linear | Medium | multi-lora-batched-linear | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 140 | FP8 Block-Scaled GEMM | Hard | fp8-block-scaled-gemm | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 141 | Flash Decoding Attention | Hard | flash-decoding-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 142 | RMS Norm Backward | Medium | rms-norm-backward | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 143 | Fused Residual Add and LayerNorm with Saved Statistics | Hard | fused-residual-add-layernorm | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 144 | Layer Norm Backward | Medium | layer-norm-backward | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 145 | Paged Chunked Prefill Attention | Hard | paged-chunked-prefill-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 146 | Fused Gate-Up Projection with SiLU | Hard | fused-gate-up-silu | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 147 | Gated Attention | Hard | gated-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 148 | Differential Attention | Hard | differential-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 149 | Fused RMSNorm and W8A8 Linear | Hard | rmsnorm-w8a8-linear | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 150 | Distillation KL Divergence | Medium | distillation-kl-divergence | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 151 | Muon Optimizer | Medium | muon-optimizer | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 152 | Softcapped Sliding Window Attention | Hard | softcapped-sliding-window-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 153 | Fused RoPE Causal Attention | Hard | fused-rope-causal-attention | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 154 | Fused Mamba-2 SSD Scan | Hard | fused-mamba2-ssd-scan | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |
| 155 | MoE Expert Weight Gradient | Medium | moe-expert-weight-gradient | done-verified | yes | sm_90 ok | sm_100 ok | done-verified | done-verified | done-verified |

(Easy = 20 problems: #1,2,3,7,8,9,19,21,23,24,31,41,52,54,62,63,65,66,68,124.
Medium and Hard follow the upstream list. Total = 125.)

## Per-arch maximization policy (user direction, 2026-11-28)

Each target arch (sm_90 Hopper, sm_100 Blackwell DC, sm_121 GB10) gets its
own separately-maximized variant via `__CUDA_ARCH__` dispatch — no shared
tuning compromises. Only the GB10 variant is runtime-measured here (the
"GB10 measured" column); sm_90/sm_100 variants are compile-verified and
tuned from first principles (OPTIMIZATION_TRICKS.md, CUTLASS patterns).
Problems whose solution is arch-neutral (elementwise/reduction kernels where
no per-arch tuning changes the shape) note that in their transcripts.

## Notes

- **41_simple_inference** is a PyTorch-language challenge upstream (its
  signature takes `torch.Tensor`/`nn.Module`, no CUDA starter exists). We
  provide an equivalent CUDA kernel (linear layer) verified locally; a
  site submission would need the PyTorch track.
