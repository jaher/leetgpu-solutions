Compute the mean cross-entropy loss of a language-model output head *without*
  materializing the full logits matrix. Given hidden states `X` of shape
  `N × D`, an output projection `W` of shape `V × D`
  (one row per vocabulary token) and integer class targets `targets` of length
  `N`, compute

  $$
  z_{i,v} = \sum_{d} X_{i,d} W_{v,d}, \qquad
  \text{loss} = \frac{1}{N} \sum_{i=0}^{N-1} \Big( \log \sum_{v=0}^{V-1} e^{z_{i,v}} - z_{i,\,\text{targets}_i} \Big)
  $$

  All tensors are 32-bit floats except `targets`, which is 32-bit integer. With a
  realistic vocabulary the `N × V` logits matrix is far larger than the inputs,
  so a fast solution fuses the matmul with an online (streaming) log-sum-exp over vocabulary
  tiles — the trick behind Liger/Apple "cut cross-entropy" kernels.

## Implementation Requirements

- Do not change the function signature.

- Do not use external libraries beyond what is available in the starter.

- Write the scalar mean loss to `loss[0]`.

- The computation must be numerically stable for large logits (subtract the row maximum).

## Example 1:

  Input:
  $$
  X = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}, \quad
  W = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \quad
  \text{targets} = \begin{bmatrix} 0 & 2 \end{bmatrix}
  $$
  Logits:
  $$
  z = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 2 & 2 \end{bmatrix}
  $$
  Row losses: $\log(2e + 1) - 1 \approx 0.8620$ and $\log(1 + 2e^2) - 2 \approx 0.7586$.

  Output: `loss` = 0.8103

## Constraints

- 1 ≤ `N` ≤ 8,192

- 1 ≤ `D` ≤ 4,096

- 2 ≤ `V` ≤ 65,536

- 0 ≤ `targets[i]` < `V`

- Logit magnitudes may reach several hundred

- Performance is measured with `N` = 4,096, `D` = 1,024, `V` = 32,768

