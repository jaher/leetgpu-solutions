Implement the **fused Mamba-2 selective state space (SSD) layer** used for prefill in
  Mamba-2 and hybrid LLMs such as Codestral Mamba, Nemotron-H and Granite 4. Each head keeps a
  `head_dim` × `state_dim` state that decays by a data-dependent
  scalar every token, takes a rank-1 update from the token, and is read out by the token's
  `C` vector. Fuse the time-step softplus, the scan, the `D` skip connection
  and the `silu(z)` output gate into one pass. All tensors are `float32`.

*(diagram omitted)*

## Implementation Requirements

  Implement `solve(x, dt, dt_bias, A, B, C, D, z, y, batch, seq_len, num_heads, head_dim, num_groups, state_dim)`:

- `x`, `z`: shape `(batch, seq_len, num_heads, head_dim)`, the SSM input and the gate input

- `dt`: shape `(batch, seq_len, num_heads)`, the raw time step

- `dt_bias`, `A`, `D`: shape `(num_heads,)`; every `A[h]` is negative

- `B`, `C`: shape `(batch, seq_len, num_groups, state_dim)`, shared by the heads of a group

- `y`: shape `(batch, seq_len, num_heads, head_dim)`, the output

  Head `h` reads group `g = h / (num_heads / num_groups)` (integer
  division), so consecutive heads share `B` and `C`. For each sequence
  `b` and head `h`, the state $S \in \mathbb{R}^{head\_dim \times state\_dim}$
  starts at zero and, for $t = 0, \ldots, seq\_len - 1$:
  $$
  \Delta_t = \text{softplus}(dt_{b,t,h} + dt\_bias_h) = \ln\!\left(1 + e^{dt_{b,t,h} + dt\_bias_h}\right),
  \qquad
  S_t = e^{\Delta_t A_h}\, S_{t-1} + \Delta_t\, x_{b,t,h}\, B_{b,t,g}^{\top}
  $$
  $$
  y_{b,t,h} = \left(S_t\, C_{b,t,g} + D_h\, x_{b,t,h}\right) \odot \text{silu}(z_{b,t,h}),
  \qquad
  \text{silu}(v) = \frac{v}{1 + e^{-v}}
  $$
  The state decays before the new token is added, and the new token's own update is included in
  its output. Sequences in the batch are independent.

- Use only native features of the framework you choose (no external libraries); keep the function signature unchanged

- Write the result into `y`; every entry of `y` must be written, and the inputs must not be modified

- Accumulate in `float32` or better. A sequential scan is correct but slow; the chunked SSD form (a masked quadratic form inside each chunk plus states carried between chunks) maps onto matrix multiplies

## Example

  Input: `batch` = 1, `seq_len` = 3, `num_heads` = 1,
  `head_dim` = 2, `num_groups` = 1, `state_dim` = 2,
  `dt` = 0, `dt_bias` = [0], `A` = [-1],
  `D` = [0.5], and every entry of `z` is 1. Rows are time steps:
  $$
  x = \begin{bmatrix} 1 & 2 \\ 0 & -1 \\ 2 & 0 \end{bmatrix},
  \quad
  B = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix},
  \quad
  C = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 0 & 1 \end{bmatrix}
  $$
  Then $\Delta_t = \ln 2$, each step decays the state by $e^{-\ln 2} = 0.5$, and
  $\text{silu}(1) = 0.7310586$:
  $$
  S_0 = \ln 2 \begin{bmatrix} 1 & 0 \\ 2 & 0 \end{bmatrix},
  \quad
  S_1 = \ln 2 \begin{bmatrix} 0.5 & 0 \\ 1 & -1 \end{bmatrix},
  \quad
  S_2 = \ln 2 \begin{bmatrix} 2.25 & 2 \\ 0.5 & -0.5 \end{bmatrix}
  $$
  $$
  S_t C_t + D x_t = \begin{bmatrix} \ln 2 + 0.5 & 2 \ln 2 + 1 \\ 0.5 \ln 2 & -0.5 \\ 2 \ln 2 + 1 & -0.5 \ln 2 \end{bmatrix},
  \quad
  y = \begin{bmatrix} 0.8722605 & 1.7445210 \\ 0.2533656 & -0.3655293 \\ 1.7445210 & -0.2533656 \end{bmatrix}
  $$

## Constraints

- All tensors are `float32`

- 1 ≤ `batch` ≤ 4; 1 ≤ `seq_len` ≤ 4,096

- 1 ≤ `num_groups` ≤ `num_heads` ≤ 32, and `num_heads` is divisible by `num_groups`

- 1 ≤ `head_dim` ≤ 128; 1 ≤ `state_dim` ≤ 128

- -16 ≤ `A` < 0; -30 ≤ `dt` + `dt_bias` ≤ 30

- Performance is measured with `batch` = 2, `seq_len` = 4,096, `num_heads` = 32, `head_dim` = 64, `num_groups` = 4, `state_dim` = 128

