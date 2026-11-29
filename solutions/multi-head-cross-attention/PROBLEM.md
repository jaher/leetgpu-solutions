Implement multi-head cross-attention, the building block used in encoder-decoder transformers such
as T5, BART, and Whisper, as well as the text-conditioning layers of diffusion models like Stable
Diffusion. Given decoder queries `Q` of shape `(M, H, D)` and encoder keys
`K` / values `V` of shape `(N, H, D)`, compute, for each head
`h`, scaled dot-product attention where every one of the `M` queries attends
to all `N` encoder positions:

$$ \text{head}_h = \text{softmax}\!\left(\frac{Q_h K_h^{\top}}{\sqrt{D}}\right) V_h $$

There is no causal mask — encoder positions are fully visible to every decoder query — and
the query length `M` may differ from the key/value length `N`. All tensors
use `float32`.

*(diagram omitted)*

## Implementation Requirements

- Implement the function `solve(Q, K, V, output, M, N, H, D)`.

- Do not change the function signature or use external libraries beyond the standard GPU framework.

- Write the result into the provided `output` buffer of shape `(M, H, D)`.

- Use scaled dot-product attention with scale factor `1 / sqrt(D)` and a softmax over the key dimension.

- No causal mask is applied — every query attends to all `N` encoder positions.

## Example

  With `M` = 2, `N` = 3, `H` = 2, `D` = 2. Tensors are
  laid out as `(position, head, dim)`. Per-head views:

  $Q_0$ (2×2):
  $$
  \begin{bmatrix}
  1 & 0 \\
  0 & 1
  \end{bmatrix}
  \qquad
  Q_1\text{ (2}\times\text{2):}
  \begin{bmatrix}
  0 & 1 \\
  1 & 0
  \end{bmatrix}
  $$
  $K_0$ (3×2):
  $$
  \begin{bmatrix}
  1 & 0 \\
  0 & 1 \\
  1 & 1
  \end{bmatrix}
  \qquad
  K_1\text{ (3}\times\text{2):}
  \begin{bmatrix}
  0 & 1 \\
  1 & 0 \\
  1 & 1
  \end{bmatrix}
  $$
  $V_0$ (3×2):
  $$
  \begin{bmatrix}
  1 & 2 \\
  3 & 4 \\
  5 & 6
  \end{bmatrix}
  \qquad
  V_1\text{ (3}\times\text{2):}
  \begin{bmatrix}
  7 & 8 \\
  9 & 10 \\
  11 & 12
  \end{bmatrix}
  $$

  **Output** (values rounded to 4 decimals):
  $$
  \text{output}_0\text{ (head 0, 2}\times\text{2):}
  \begin{bmatrix}
  3.0000 & 4.0000 \\
  3.4067 & 4.4067
  \end{bmatrix}
  \qquad
  \text{output}_1\text{ (head 1, 2}\times\text{2):}
  \begin{bmatrix}
  9.0000 & 10.0000 \\
  9.4067 & 10.4067
  \end{bmatrix}
  $$

## Constraints

- 1 ≤ `M` ≤ 4,096

- 1 ≤ `N` ≤ 4,096

- 1 ≤ `H` ≤ 64

- 1 ≤ `D` ≤ 256

- All tensor values are `float32`

- Performance is measured with `M` = 1,024, `N` = 2,048, `H` = 16, `D` = 128

