Implement the fused pre-norm residual block entry used in GPT-2, BERT, and most LayerNorm
  transformers: add the sublayer output `x` to the residual stream
  `residual`, apply Layer Normalization with learned `gamma` and
  `beta`, and in the same pass write out everything the next layer and the backward pass
  need. All inputs are float32; `x` and `residual` have shape
  `(N, C)` (one row per token), `gamma` and `beta` have shape
  `(C,)`. You must produce four outputs: the normalized output `y`
  `(N, C)`, the updated residual stream `residual_out` `(N, C)`,
  and the per-row `mean` and reciprocal standard deviation `rstd`, each of
  shape `(N,)`.

*(diagram omitted)*

  With $\varepsilon$ = `eps`, for each row $i$ and column $j$:

  $$
  \begin{align}
  h_{i,j} &= x_{i,j} + \text{residual}_{i,j} \\
  \mu_i &= \frac{1}{C}\sum_{k=0}^{C-1} h_{i,k}, \qquad
  r_i = \frac{1}{\sqrt{\frac{1}{C}\sum_{k=0}^{C-1} \left(h_{i,k} - \mu_i\right)^2 + \varepsilon}} \\
  y_{i,j} &= \left(h_{i,j} - \mu_i\right) r_i \, \gamma_j + \beta_j
  \end{align}
  $$

  Store $h$ in `residual_out`, $\mu$ in `mean`, and $r$ in
  `rstd`. The variance is the biased (population) variance. Rows may have a large mean
  relative to their spread, so compute the variance in a numerically stable way.

## Implementation Requirements

- Use only native features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

- The results must be stored in `y`, `residual_out`, `mean`,
      and `rstd`

- The outputs are not zero-initialized; every element must be written

## Example

  Input (`N` = 2, `C` = 4, `eps` = 1e-5):
  $$
  x = \begin{bmatrix} 1.0 & 2.0 & 3.0 & 4.0 \\ 0.0 & 0.0 & 2.0 & 2.0 \end{bmatrix}, \quad
  \text{residual} = \begin{bmatrix} 1.0 & 0.0 & -1.0 & 0.0 \\ 1.0 & 1.0 & -1.0 & -1.0 \end{bmatrix}
  $$
  $$
  \gamma = \begin{bmatrix} 1.0 & 2.0 & 1.0 & 0.5 \end{bmatrix}, \quad
  \beta = \begin{bmatrix} 0.0 & 0.0 & 1.0 & 0.0 \end{bmatrix}
  $$
  Output:
  $$
  y = \begin{bmatrix} -0.5773 & -1.1547 & 0.4227 & 0.8660 \\ 0.0000 & 0.0000 & 1.0000 & 0.0000 \end{bmatrix}, \quad
  \text{residual\_out} = \begin{bmatrix} 2.0 & 2.0 & 2.0 & 4.0 \\ 1.0 & 1.0 & 1.0 & 1.0 \end{bmatrix}
  $$
  $$
  \text{mean} = \begin{bmatrix} 2.5 & 1.0 \end{bmatrix}, \quad
  \text{rstd} = \begin{bmatrix} 1.1547 & 316.2278 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `N` ≤ 65,536

- 1 ≤ `C` ≤ 16,384

- All tensors are float32

- Values of `x` and `residual` are in [−1,000, 1,000]; values of
      `gamma` are in [−2, 2] and `beta` in [−0.5, 0.5]

- 1e-6 ≤ `eps` ≤ 1.0

- Performance is measured with `N` = 16,384, `C` = 4,096

