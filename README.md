# leetgpu-solutions

CUDA solutions to all 125 LeetGPU challenges (https://leetgpu.com/challenges).

- Hardware: NVIDIA GB10 (sm_121), CUDA 13.0, verified locally before each commit.
- Layout: `solutions/<slug>/solution.cu` per problem, shared
  `harness/` (build + correctness check against a CPU reference on GB10),
  progress table below.
- Slugs follow the challenge list; mapping to the upstream repo's numbered
  directories is noted in each solution dir when non-obvious.

## Progress

| # | Problem | Difficulty | Slug | Status | Verified on GB10 |
|---|---------|------------|------|--------|------------------|
| 1 | Vector Addition | Easy | vector-addition | done-verified | yes |
| 2 | Matrix Multiplication | Easy | matrix-multiplication | done-verified | yes |
| 3 | Matrix Transpose | Easy | matrix-transpose | done-verified | yes |
| 4 | Reduction | Medium | reduction | done-verified | yes | |
| 5 | Softmax | Medium | softmax | done-verified | yes | |
| 6 | Softmax Attention | Medium | softmax-attention | done-verified | yes | |
| 7 | Color Inversion | Easy | color-inversion | done-verified | yes |
| 8 | Matrix Addition | Easy | matrix-addition | done-verified | yes |
| 9 | 1D Convolution | Easy | 1d-convolution | done-verified | yes |
| 10 | 2D Convolution | Medium | 2d-convolution | done-verified | yes | |
| 11 | 3D Convolution | Medium | 3d-convolution | done-verified | yes | |
| 12 | Multi-Head Attention | Hard | multi-head-attention | pending | |
| 13 | Histogramming | Medium | histogramming | pending | |
| 14 | Multi-Agent Simulation | Hard | multi-agent-sim | pending | |
| 15 | Sorting | Hard | sorting | pending | |
| 16 | Prefix Sum | Medium | prefix-sum | pending | |
| 17 | Dot Product | Medium | dot-product | pending | |
| 18 | Sparse Matrix-Vector Multiplication | Medium | sparse-matrix-vector-multiplication | pending | |
| 19 | Reverse Array | Easy | reverse-array | done-verified | yes |
| 20 | K-Means Clustering | Hard | kmeans-clustering | pending | |
| 21 | ReLU | Easy | relu | done-verified | yes |
| 22 | GEMM | Medium | gemm | done-verified | yes | |
| 23 | Leaky ReLU | Easy | leaky-relu | done-verified | yes | |
| 24 | Rainbow Table | Easy | rainbow-table | done-verified | yes | |
| 25 | Categorical Cross Entropy Loss | Medium | categorical-cross-entropy-loss | pending | |
| 26 | Multi-Head Cross-Attention | Hard | multi-head-cross-attention | pending | |
| 27 | Mean Squared Error | Medium | mean-squared-error | pending | |
| 28 | Gaussian Blur | Medium | gaussian-blur | pending | |
| 29 | Top K Selection | Medium | top-k-selection | done-verified | yes |
| 30 | Batched Matrix Multiplication | Medium | batched-matrix-multiplication | pending | |
| 31 | Matrix Copy | Easy | matrix-copy | done-verified | yes | |
| 32 | INT8 Quantized MatMul | Medium | int8-quantized-matmul | pending | |
| 33 | Ordinary Least Squares | Medium | ordinary-least-squares | pending | |
| 34 | Logistic Regression | Medium | logistic-regression | pending | |
| 35 | Monte Carlo Integration | Medium | monte-carlo-integration | pending | |
| 36 | Radix Sort | Hard | radix-sort | pending | |
| 37 | Matrix Power | Medium | matrix-power | pending | |
| 38 | Nearest Neighbor | Medium | nearest-neighbor | pending | |
| 39 | Fast Fourier Transform | Hard | fast-fourier-transform | pending | |
| 40 | Batch Normalization | Medium | batch-normalization | pending | |
| 41 | Simple Inference | Easy | simple-inference | done-verified (CUDA-equivalent; site submission is PyTorch track) | yes |
| 42 | 2D Max Pooling | Medium | 2d-max-pooling | pending | |
| 43 | Count Array Element | Medium | count-array-element | pending | |
| 44 | Count 2D Array Element | Medium | count-2d-array-element | pending | |
| 45 | Count 3D Array Element | Medium | count-3d-array-element | pending | |
| 46 | BFS Shortest Path | Hard | bfs-shortest-path | pending | |
| 47 | Subarray Sum | Medium | subarray-sum | pending | |
| 48 | 2D Subarray Sum | Medium | 2d-subarray-sum | pending | |
| 49 | 3D Subarray Sum | Medium | 3d-subarray-sum | pending | |
| 50 | RMS Normalization | Medium | rms-normalization | pending | |
| 51 | Max Subarray Sum | Medium | max-subarray-sum | pending | |
| 52 | Sigmoid Linear Unit (SiLU) | Easy | silu | done-verified | yes | |
| 53 | Causal Self-Attention | Hard | causal-attention | pending | |
| 54 | Swish-Gated Linear Unit (SwiGLU) | Easy | swiglu | done-verified | yes | |
| 55 | Attention with Linear Biases | Medium | attn-w-linear-bias | pending | |
| 56 | Linear Self-Attention | Hard | linear-attention | pending | |
| 57 | FP16 Batched Matrix Multiplication | Medium | fp16-batched-matmul | pending | |
| 58 | FP16 Dot Product | Medium | fp16-dot-product | pending | |
| 59 | Sliding Window Self-Attention | Hard | sliding-window-attn | pending | |
| 60 | Top-p Sampling | Medium | top-p-sampling | pending | |
| 61 | Rotary Positional Embedding | Medium | rope-embedding | pending | |
| 62 | Value Clipping | Easy | value-clipping | done-verified | yes | |
| 63 | Interleave Arrays | Easy | interleave | done-verified | yes | |
| 64 | Weight Dequantization | Medium | weight-dequantization | pending | |
| 65 | Gaussian Error Gated Linear Unit (GEGLU) | Easy | geglu | done-verified | yes | |
| 66 | RGB to Grayscale | Easy | rgb-to-grayscale | done-verified | yes | |
| 67 | MoE Top-K Gating | Medium | moe-topk-gating | pending | |
| 68 | Sigmoid Activation | Easy | sigmoid | done-verified | yes | |
| 69 | 2D Jacobi Stencil | Medium | jacobi-stencil-2d | pending | |
| 70 | Segmented Exclusive Prefix Sum | Medium | segmented-prefix-sum | pending | |
| 71 | Parallel Merge | Medium | parallel-merge | pending | |
| 72 | Stream Compaction | Medium | stream-compaction | pending | |
| 73 | All-Pairs Shortest Paths | Hard | all-pairs-shortest-paths | pending | |
| 74 | GPT-2 Transformer Block | Hard | gpt2-block | pending | |
| 75 | Sparse Matrix-Dense Matrix Multiplication | Medium | sparse-matrix-dense-matmul | pending | |
| 76 | Adder Transformer Inference | Medium | adder-transformer | pending | |
| 77 | Integral Image | Medium | integral-image | pending | |
| 78 | 2D FFT | Medium | 2d-fft | pending | |
| 79 | Connected Components | Medium | connected-components | pending | |
| 80 | Grouped Query Attention | Medium | grouped-query-attention | pending | |
| 81 | INT4 Weight-Only Quantized MatMul | Medium | int4-matmul | pending | |
| 82 | Linear Recurrence | Medium | linear-recurrence | pending | |
| 83 | Fused Residual Add and RMS Norm | Medium | fused-residual-add-rms-norm | pending | |
| 84 | SwiGLU MLP Block | Medium | swiglu-mlp-block | pending | |
| 85 | LoRA Linear | Medium | lora-linear | pending | |
| 86 | Paged KV-Cache Attention | Medium | paged-attention | pending | |
| 87 | Speculative Decoding Verification | Medium | speculative-decoding-verification | pending | |
| 88 | Shared-Prefix Cascade Attention | Medium | shared-prefix-attention | pending | |
| 89 | NVFP4 Matrix Multiplication | Hard | fp4-matmul | pending | |
| 90 | Causal Depthwise Conv1d | Medium | causal-depthwise-conv1d | pending | |
| 91 | MoE Token Dispatch | Medium | moe-token-dispatch | pending | |
| 92 | Decaying Causal Attention | Medium | decaying-causal-attention | pending | |
| 93 | Llama Transformer Block | Hard | llama-transformer-block | pending | |
| 94 | SSM Selective Scan | Medium | ssm-selective-scan | pending | |
| 95 | TurboQuant KV Cache Attention | Hard | turboquant-attention | pending | |
| 96 | INT8 KV-Cache Attention | Medium | int8-kv-cache-attention | pending | |
| 97 | (upstream 97 — none) | | | | |
| 98 | Beam Search Step | Medium | beam-search-step | pending | |
| 99 | Grouped GEMM | Medium | grouped-gemm | pending | |
| 101 | N-body Gravitational Force | Medium | n-body-force | pending | |
| 102 | Variable-Length Causal Attention | Medium | varlen-causal-attention | pending | |
| 103 | Hadamard Transform | Medium | hadamard-transform | pending | |
| 104 | Min-P Sampling | Medium | min-p-sampling | pending | |
| 105 | Group Normalization | Medium | group-normalization | pending | |
| 106 | Token Embedding Layer | Medium | token-embedding-layer | pending | |
| 107 | PPO Clipped Surrogate Loss | Medium | ppo-clipped-surrogate-loss | pending | |
| 108 | DPO Sequence Loss | Medium | dpo-sequence-loss | pending | |
| 109 | GRPO Surrogate Loss | Medium | grpo-surrogate-loss | pending | |
| 110 | Parallel Reverse Scan (GAE) | Medium | gae-reverse-scan | pending | |
| 111 | Softmax Attention Backward | Medium | softmax-attention-backward | pending | |
| 112 | Attention with Sinks | Medium | attention-with-sinks | pending | |
| 113 | Layer Normalization | Medium | layer-normalization | pending | |
| 114 | Multi-Head Latent Attention Decode | Hard | multi-head-latent-attention | pending | |
| 115 | Fused QKV Projection with RoPE and KV Cache Update | Medium | fused-qkv-rope-kv-cache-update | pending | |
| 116 | Diffusion Transformer Block | Hard | dit-block | pending | |
| 117 | Non-Maximum Suppression | Hard | non-max-suppression | pending | |
| 118 | Vision Transformer Patch Embedding | Medium | vit-patch-embedding | pending | |
| 119 | Block-Sparse KV Selection Attention | Hard | block-sparse-kv-selection | pending | |
| 120 | Kimi Delta Attention | Medium | kimi-delta-attention | pending | |
| 121 | Fused Logit Penalties | Medium | fused-logit-penalties | pending | |
| 122 | Hamming Top-K Search | Medium | hamming-top-k | pending | |
| 124 | GELU Activation | Easy | gelu | done-verified | yes | |
| 125 | Scatter Add | Medium | scatter-add | pending | |
| 126 | Row-wise Argmax | Medium | row-argmax | pending | |
| 127 | Fused AdamW | Medium | fused-adamw | pending | |
| 128 | Split-KV Attention Reduction | Medium | split-kv-attention-reduction | pending | |
| 129 | Fused Linear Cross Entropy | Hard | fused-linear-cross-entropy | pending | |
| 130 | Fused MoE SwiGLU Layer | Hard | fused-moe-swiglu | pending | |
| 131 | Fused LayerNorm Linear GELU | Medium | fused-layernorm-linear-gelu | pending | |
| 132 | Speculative Tree Attention | Hard | speculative-tree-attention | pending | |
| 133 | Multi-LoRA Batched Linear | Medium | multi-lora-batched-linear | pending | |
| 140 | FP8 Block-Scaled GEMM | Hard | fp8-block-scaled-gemm | pending | |
| 141 | Flash Decoding Attention | Hard | flash-decoding-attention | pending | |
| 142 | RMS Norm Backward | Medium | rms-norm-backward | pending | |
| 143 | Fused Residual Add and LayerNorm with Saved Statistics | Hard | fused-residual-add-layernorm | pending | |
| 144 | Layer Norm Backward | Medium | layer-norm-backward | pending | |
| 145 | Paged Chunked Prefill Attention | Hard | paged-chunked-prefill-attention | pending | |
| 146 | Fused Gate-Up Projection with SiLU | Hard | fused-gate-up-silu | pending | |
| 147 | Gated Attention | Hard | gated-attention | pending | |
| 148 | Differential Attention | Hard | differential-attention | pending | |
| 149 | Fused RMSNorm and W8A8 Linear | Hard | rmsnorm-w8a8-linear | pending | |
| 150 | Distillation KL Divergence | Medium | distillation-kl-divergence | pending | |
| 151 | Muon Optimizer | Medium | muon-optimizer | pending | |
| 152 | Softcapped Sliding Window Attention | Hard | softcapped-sliding-window-attention | pending | |
| 153 | Fused RoPE Causal Attention | Hard | fused-rope-causal-attention | pending | |
| 154 | Fused Mamba-2 SSD Scan | Hard | fused-mamba2-ssd-scan | pending | |
| 155 | MoE Expert Weight Gradient | Medium | moe-expert-weight-gradient | pending | |

(Easy = 20 problems: #1,2,3,7,8,9,19,21,23,24,31,41,52,54,62,63,65,66,68,124.
Medium and Hard follow the upstream list. Total = 125.)

## Notes

- **41_simple_inference** is a PyTorch-language challenge upstream (its
  signature takes `torch.Tensor`/`nn.Module`, no CUDA starter exists). We
  provide an equivalent CUDA kernel (linear layer) verified locally; a
  site submission would need the PyTorch track.
