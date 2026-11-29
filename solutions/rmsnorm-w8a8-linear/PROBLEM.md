Implement the **fused RMSNorm + W8A8 linear layer** used by int8 LLM inference
  (SmoothQuant-style W8A8). Each token row of `x` is RMS-normalized and scaled by
  `gamma`, then quantized on the fly to `int8` with its own symmetric
  per-token scale. The int8 activations are multiplied by an `int8` weight matrix that
  was quantized offline with one scale per output channel, the products are accumulated as
  integers, and the result is dequantized to `float32`.

*(diagram omitted)*

## Implementation Requirements

  Implement `solve(x, gamma, W, w_scale, output, M, N, K)`:

- `x`: shape `(M, K)`, `float32`, one row per token

- `gamma`: shape `(K,)`, `float32`, the RMSNorm weight

- `W`: shape `(N, K)`, `int8` with values in [-127, 127]

- `w_scale`: shape `(N,)`, `float32`, one scale per output channel

- `output`: shape `(M, N)`, `float32`

  For token row $i$, with $\epsilon = 10^{-6}$:
  $$
  y_{i,k} = \frac{x_{i,k}}{\sqrt{\frac{1}{K}\sum_{k'=0}^{K-1} x_{i,k'}^2 + \epsilon}} \, \gamma_k, \qquad
  s_i = \frac{\max_k |y_{i,k}|}{127}, \qquad
  q_{i,k} = \text{clamp}\!\left(\text{round}\!\left(\frac{y_{i,k}}{s_i}\right), -127, 127\right)
  $$
  where round is round-to-nearest (ties to even). If $s_i = 0$, every $q_{i,k} = 0$. Then
  $$
  \text{output}[i, j] = s_i \cdot \text{w_scale}_j \cdot \sum_{k=0}^{K-1} q_{i,k} \, W_{j,k}
  $$

- Use only native features of the framework you choose (no external libraries); keep the function signature unchanged

- Write the result into `output`; every element must be written

- The activations must really be quantized to int8 levels; the sums $\sum_k q_{i,k} W_{j,k}$ are integers and should be accumulated exactly (for example in `int32`)

- Floating-point rounding may move an activation that lies right on a rounding boundary to the neighbouring level; the tolerance allows for this

## Example

  Input: `M` = 2, `N` = 3, `K` = 4, `gamma` = [1, 1, 1, 1],
  `w_scale` = [0.5, 0.25, 0.01]:
  $$
  x = \begin{bmatrix} 3 & -1 & 0 & 1 \\ 1 & 1 & 1 & 1 \end{bmatrix}, \quad
  W = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 2 & -2 & 0 \\ 10 & 10 & 10 & 10 \end{bmatrix}
  $$

  Row 0 has mean square 2.75, so $y_0 = x_0 / 1.65831$ and $s_0 = 1.80907 / 127 = 0.0142446$;
  $q_0 = [127, -42, 0, 42]$ and the integer dot products with the rows of $W$ are
  $[127, -84, 1270]$. Row 1 normalizes to all ones, so $s_1 \approx 1/127$, $q_1 = [127, 127, 127, 127]$
  and the dot products are $[127, 0, 5080]$. Scaling by $s_i \cdot \text{w_scale}_j$:
  $$
  \text{output} = \begin{bmatrix} 0.9045 & -0.2991 & 0.1809 \\ 0.5000 & 0.0000 & 0.4000 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `M` ≤ 8,192

- 1 ≤ `N` ≤ 16,384

- 1 ≤ `K` ≤ 8,192

- `x` is drawn from a standard normal distribution, possibly scaled, with a few outlier channels or tokens up to about 60× larger; rows may be all zero

- `gamma` is in [0.5, 1.5]; `w_scale` is about 1 / (127 · √K)

- Performance is measured with `M` = 4,096, `N` = 4,096, `K` = 4,096

