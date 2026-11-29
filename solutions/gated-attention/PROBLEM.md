Implement **gated attention** (Qiu et al., 2025). In addition to standard multi-head
  causal attention, every head applies its own element-wise sigmoid gate to its output. The gate
  is not given: it is computed from the layer input `X` through a learned projection
  `W_g`, so the gate projection is a full matrix multiplication that an efficient kernel
  should fuse with the attention computation instead of materializing it separately. All tensors
  are `float32`.

*(diagram omitted)*

## Implementation Requirements

  Implement `solve(Q, K, V, X, W_g, output, M, d_model, h)`:

- `Q`, `K`, `V`: shape `(M, d_model)`, query, key, and value matrices

- `X`: shape `(M, d_model)`, the layer input the gate is computed from

- `W_g`: shape `(d_model, d_model)`, gate projection weights

- `output`: shape `(M, d_model)`, the gated attention output

- `M`: number of tokens; `d_model`: model dimension, divisible by `h`;
    `h`: number of attention heads, head dimension `d_k = d_model / h`

  For head `j = 0..h-1`, let `Q_j`, `K_j`, `V_j` be the column
  blocks `[j·d_k, (j+1)·d_k)` of `Q`, `K`, `V`, and let
  `G_j` be the same column block of the gate-logit matrix `X W_g`:
  $$
  head_j = \mathrm{softmax}\!\left(\frac{Q_j K_j^T}{\sqrt{d_k}} + \mathrm{causal\_mask}\right) V_j,
  \qquad output_j = head_j \odot \sigma(G_j)
  $$
  $$
  output = \mathrm{concat}(output_0, \ldots, output_{h-1})
  $$
  where `causal_mask` sets every position `(i, j)` with `j > i` to
  `-∞` before the softmax, so a token can only attend to itself and earlier tokens.

- Use only native features of the framework you choose (no external libraries); keep the function signature unchanged

- Write the result into `output`; every entry of `output` must be written

- Accumulate the GEMM in `float32` or better; compute the softmax in `float32` with max subtraction

## Example

  Input: `M` = 3, `d_model` = 4, `h` = 2:
  $$
  X = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 2 \\ 2 & 1 & 0 & 1 \end{bmatrix},
  \quad
  W_g = \begin{bmatrix} 1 & 0 & -1 & 0 \\ 0 & 1 & 0 & -1 \\ 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}
  $$
  $$
  Q = \begin{bmatrix} 1 & 2 & 0 & 1 \\ 0 & 1 & 2 & 0 \\ 1 & 0 & 1 & 2 \end{bmatrix},
  \quad
  K = \begin{bmatrix} 2 & 0 & 1 & 1 \\ 1 & 1 & 0 & 2 \\ 0 & 2 & 1 & 0 \end{bmatrix},
  \quad
  V = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \end{bmatrix}
  $$
  Output:
  $$
  output = \begin{bmatrix}
  0.9525741 & 1.7615942 & 1.5000000 & 2.9242343 \\
  2.6895983 & 4.1212902 & 3.3314223 & 3.4961277 \\
  2.8680652 & 3.1115429 & 1.6336840 & 3.5372488
  \end{bmatrix}
  $$

## Constraints

- All tensors are float32

- `1` ≤ `M` ≤ 4,096

- `d_model` up to 512, divisible by `h`; `h` up to 8

- Inputs `Q`, `K`, `V`, `X` are drawn from signed ranges; `W_g` is scaled so gate values stay in a range where the sigmoid is not saturated

- Performance is measured with `M` = 4,096, `d_model` = 512, `h` = 8

