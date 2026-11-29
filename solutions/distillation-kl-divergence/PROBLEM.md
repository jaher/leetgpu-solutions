In knowledge distillation, a small student LLM is trained to match the full next-token
  distribution of a larger teacher. For each of `N` token positions, compute the forward
  KL divergence between the temperature-softened teacher and student distributions over a vocabulary
  of `V` entries. The inputs `teacher_logits` and `student_logits`
  are float32 matrices of shape `(N, V)`. Write one float32 value per row to
  `kl`, a vector of shape `(N,)`.

*(diagram omitted)*

  With temperature $T$ = `temperature`, let $a_{i,j} = \text{teacher_logits}_{i,j} / T$
  and $b_{i,j} = \text{student_logits}_{i,j} / T$. For each row $i$:

  $$
  \begin{align}
  p_{i,j} &= \frac{e^{a_{i,j}}}{\sum_{k=0}^{V-1} e^{a_{i,k}}}, \qquad
  q_{i,j} = \frac{e^{b_{i,j}}}{\sum_{k=0}^{V-1} e^{b_{i,k}}} \\
  \text{kl}_i &= \sum_{j=0}^{V-1} p_{i,j} \left( \log p_{i,j} - \log q_{i,j} \right)
  \end{align}
  $$

  This is $\mathrm{KL}(p \,\|\, q)$ with the teacher as the reference distribution. No
  $T^2$ factor is applied. Logits can be large in magnitude, so the exponentials must be
  computed in a numerically stable way.

## Implementation Requirements

- Use only native features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

- The final result must be stored in `kl`

- `kl` is not zero-initialized; every element must be written

## Example 1

  Input (`N` = 2, `V` = 3, `temperature` = 1.0):
  $$
  \text{teacher_logits} = \begin{bmatrix} 1.0 & 2.0 & 3.0 \\ 0.0 & 0.0 & 0.0 \end{bmatrix}, \quad
  \text{student_logits} = \begin{bmatrix} 3.0 & 2.0 & 1.0 \\ 0.0 & 0.0 & 0.0 \end{bmatrix}
  $$
  Output:
  $$
  \text{kl} = \begin{bmatrix} 1.1504 & 0.0000 \end{bmatrix}
  $$

## Example 2

  Input (`N` = 2, `V` = 3, `temperature` = 2.0):
  $$
  \text{teacher_logits} = \begin{bmatrix} 1.0 & 2.0 & 3.0 \\ 0.0 & 0.0 & 0.0 \end{bmatrix}, \quad
  \text{student_logits} = \begin{bmatrix} 3.0 & 2.0 & 1.0 \\ 0.0 & 0.0 & 0.0 \end{bmatrix}
  $$
  Output:
  $$
  \text{kl} = \begin{bmatrix} 0.3202 & 0.0000 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `N` ≤ 65,536

- 1 ≤ `V` ≤ 262,144

- 0.5 ≤ `temperature` ≤ 10.0

- All logits are float32 values in [−500, 500]

- Performance is measured with `N` = 2,048, `V` = 128,256,
      `temperature` = 2.0

