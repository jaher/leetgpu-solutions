Implement the causal **differential attention** layer of the Differential Transformer.
  Every head splits its query and key into two halves, computes two causal softmax attention maps, and
  attends with their difference `A1 - λ·A2`, which cancels attention noise
  that both maps share. The per-head result is RMS-normalized over its `2 × head_dim`
  features and scaled by `1 - lambda_init`. All tensors are `float32`.

*(diagram omitted)*

## Implementation Requirements

  Implement `solve(Q, K, V, lambdas, output, seq_len, num_heads, head_dim, lambda_init)`:

- `Q`, `K`, `V`: shape `(seq_len, num_heads, 2 * head_dim)`

- `lambdas`: shape `(num_heads,)`, the per-head weight λh of the second map

- `output`: shape `(seq_len, num_heads, 2 * head_dim)`

- `lambda_init`: a scalar; the normalized output is multiplied by `1 - lambda_init`

  For head $h$ with $d = \text{head_dim}$, let $Q_1, K_1$ be features $0 \ldots d-1$ and
  $Q_2, K_2$ be features $d \ldots 2d-1$ of `Q[:, h]` and `K[:, h]`. For query
  row $i$ and key $t \le i$:
  $$
  A_1[i, t] = \text{softmax}_t\!\left(\frac{Q_1[i] \cdot K_1[t]}{\sqrt{d}}\right), \quad
  A_2[i, t] = \text{softmax}_t\!\left(\frac{Q_2[i] \cdot K_2[t]}{\sqrt{d}}\right)
  $$
  with keys $t > i$ masked out of both softmaxes. Then
  $$
  O[i] = \sum_{t=0}^{i} \left(A_1[i, t] - \lambda_h A_2[i, t]\right) V[t, h], \qquad
  \text{output}[i, h] = (1 - \text{lambda_init}) \cdot
  \frac{O[i]}{\sqrt{\frac{1}{2d}\sum_{j=0}^{2d-1} O[i]_j^2 + 10^{-5}}}
  $$

- Use only native features of the framework you choose (no external libraries); keep the function signature unchanged

- Write the result into `output`; every element must be written

- Compute scores and accumulate in `float32` or better; reduced-precision (TF32/FP16) products exceed the tolerance

## Example

  Input: `seq_len` = 2, `num_heads` = 1, `head_dim` = 1,
  `lambdas` = [0.5], `lambda_init` = 0.2. Each row below is one token's
  `2 × head_dim` features for head 0:
  $$
  Q = \begin{bmatrix} 1 & 0 \\ 1 & 0 \end{bmatrix}, \quad
  K = \begin{bmatrix} 0 & 5 \\ 1 & 7 \end{bmatrix}, \quad
  V = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}
  $$

  $Q_2 = 0$, so $A_2$ is a uniform causal average. Row 0 sees only key 0: $A_1 = A_2 = [1]$, so
  $O[0] = 0.5 \cdot [2, 0] = [1, 0]$, whose RMS is $\sqrt{0.5}$. Row 1 has
  $A_1 = \text{softmax}([0, 1]) = [0.2689, 0.7311]$ and $A_2 = [0.5, 0.5]$, so the weights are
  $[0.0189, 0.4811]$ and $O[1] = [0.0379, 0.9621]$. After RMS normalization and the factor 0.8:
  $$
  \text{output} = \begin{bmatrix} 1.1314 & 0 \\ 0.0445 & 1.1305 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `seq_len` ≤ 8,192

- 1 ≤ `num_heads` ≤ 64

- 1 ≤ `head_dim` ≤ 128

- -1 ≤ `lambdas[h]` ≤ 1 and 0 ≤ `lambda_init` < 1

- `Q`, `K`, `V` are drawn from a standard normal distribution; `Q` may be scaled so that scores reach about ±30

- When $O[i]$ is all zeros the output row is all zeros

- Performance is measured with `seq_len` = 4,096, `num_heads` = 32, `head_dim` = 64

