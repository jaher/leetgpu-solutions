Implement the backward pass of Layer Normalization, the foundational normalization layer used in
  GPT-2, BERT, ViT, and standard transformer architectures. The forward pass normalized each row
  (token) of the float32 input `x` of shape `(N, C)` using per-row
  `mean` and reciprocal standard deviation `rstd`, and applied per-feature
  learned scale `gamma` and shift `beta`. Given `x`,
  `gamma`, `mean`, `rstd`, and the upstream gradient `dy`
  of shape `(N, C)`, compute the input gradient `dx` of shape
  `(N, C)` and the parameter gradients `dgamma` and `dbeta`, each of
  shape `(C,)`.

*(diagram omitted)*

  For each row $i$ and column $j$, with normalized value $\hat{x}_{i,j} = (x_{i,j} - \mu_i) r_i$
  and scaled upstream gradient $g_{i,j} = dy_{i,j} \gamma_j$:

  $$
  \begin{align}
  dx_{i,j} &= r_i \left( g_{i,j} - \frac{1}{C}\sum_{k=0}^{C-1} g_{i,k} - \hat{x}_{i,j} \cdot \frac{1}{C}\sum_{k=0}^{C-1} g_{i,k} \hat{x}_{i,k} \right) \\
  d\gamma_j &= \sum_{i=0}^{N-1} dy_{i,j} \hat{x}_{i,j} \\
  d\beta_j &= \sum_{i=0}^{N-1} dy_{i,j}
  \end{align}
  $$

## Implementation Requirements

- Use only native features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

- The results must be stored in `dx`, `dgamma`, and `dbeta`

- `dx`, `dgamma`, and `dbeta` are not zero-initialized; every element must be written

## Example

  Input (`N` = 2, `C` = 4):
  $$
  x = \begin{bmatrix} 1.0 & 2.0 & 3.0 & 4.0 \\ -1.0 & 0.0 & 0.0 & 1.0 \end{bmatrix}, \quad
  \gamma = \begin{bmatrix} 1.0 & 1.0 & 1.0 & 1.0 \end{bmatrix}
  $$
  $$
  \text{mean} = \begin{bmatrix} 2.5 & 0.0 \end{bmatrix}, \quad
  \text{rstd} = \begin{bmatrix} 0.8944 & 1.4142 \end{bmatrix}
  $$
  $$
  dy = \begin{bmatrix} 1.0 & 1.0 & 1.0 & 1.0 \\ 1.0 & 0.0 & 0.0 & 1.0 \end{bmatrix}
  $$
  Output:
  $$
  dx = \begin{bmatrix} 0.0000 & 0.0000 & 0.0000 & 0.0000 \\ 0.7071 & -0.7071 & -0.7071 & 0.7071 \end{bmatrix}
  $$
  $$
  d\gamma = \begin{bmatrix} -2.7559 & -0.4472 & 0.4472 & 2.7559 \end{bmatrix}, \quad
  d\beta = \begin{bmatrix} 2.0000 & 1.0000 & 1.0000 & 2.0000 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `N` ≤ 65,536

- 1 ≤ `C` ≤ 16,384

- All tensors are float32

- Values of `x` are in [−250, 250]; values of `dy` are in [−10, 10]; values of `gamma` are in [−2, 2]

- Performance is measured with `N` = 16,384, `C` = 4,096

