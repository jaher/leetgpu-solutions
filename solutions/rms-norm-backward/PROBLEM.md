Implement the backward pass of RMS Normalization, the normalization layer used in every block of
  LLaMA, Mistral, and Qwen. The forward pass normalized each row (token) of the float32 input
  `x` of shape `(N, C)` and scaled it by a learned per-feature
  `weight` of shape `(C,)`. Given `x`, `weight`, and the
  upstream gradient `dy` of shape `(N, C)`, compute the input gradient
  `dx` of shape `(N, C)` and the weight gradient `dweight` of shape
  `(C,)`. The per-row statistic is not saved from the forward pass and must be
  recomputed.

*(diagram omitted)*

  With $\varepsilon$ = `eps`, for each row $i$ and column $j$:

  $$
  \begin{align}
  r_i &= \frac{1}{\sqrt{\frac{1}{C}\sum_{k=0}^{C-1} x_{i,k}^2 + \varepsilon}}, \qquad
  \hat{x}_{i,j} = x_{i,j}\, r_i, \qquad
  g_{i,j} = dy_{i,j}\, w_j \\
  dx_{i,j} &= r_i \left( g_{i,j} - \hat{x}_{i,j} \cdot \frac{1}{C}\sum_{k=0}^{C-1} g_{i,k}\, \hat{x}_{i,k} \right) \\
  dweight_j &= \sum_{i=0}^{N-1} dy_{i,j}\, \hat{x}_{i,j}
  \end{align}
  $$

## Implementation Requirements

- Use only native features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

- The results must be stored in `dx` and `dweight`

- `dx` and `dweight` are not zero-initialized; every element must be
      written

## Example

  Input (`N` = 2, `C` = 4, `eps` = 1e-5):
  $$
  x = \begin{bmatrix} 1.0 & -1.0 & 1.0 & -1.0 \\ 2.0 & 0.0 & 0.0 & 0.0 \end{bmatrix}, \quad
  dy = \begin{bmatrix} 1.0 & 1.0 & 1.0 & 1.0 \\ 1.0 & 0.0 & 0.0 & 1.0 \end{bmatrix}, \quad
  weight = \begin{bmatrix} 1.0 & 2.0 & 0.5 & 1.0 \end{bmatrix}
  $$
  Output:
  $$
  dx = \begin{bmatrix} 1.3750 & 1.6250 & 0.8750 & 0.6250 \\ 0.0000 & 0.0000 & 0.0000 & 1.0000 \end{bmatrix}, \quad
  dweight = \begin{bmatrix} 3.0000 & -1.0000 & 1.0000 & -1.0000 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `N` ≤ 65,536

- 1 ≤ `C` ≤ 16,384

- All tensors are float32

- Values of `x` are in [−250, 250]; values of `dy` are in
      [−10, 10]; values of `weight` are in [−2, 2]

- 1e-6 ≤ `eps` ≤ 1.0

- Performance is measured with `N` = 16,384, `C` = 4,096

