Compute the weight gradients of a Mixture-of-Experts (MoE) expert projection in the backward
  pass. Routed tokens have already been sorted by expert: the activations `X`
  (`M_total × K`) and the upstream gradients `dY`
  (`M_total × N`) are partitioned into `G` contiguous row groups whose
  boundaries are given by `group_offsets` (length `G + 1`). For every expert
  `g`, with `s = group_offsets[g]` and `e = group_offsets[g+1]`,
  compute `dW[g] = X[s:e]T × dY[s:e]`, a `K × N`
  matrix. All floating-point tensors are 32-bit.

  $$
  dW[g]_{k,n} = \sum_{m=s}^{e-1} X_{m,k}\, dY_{m,n}
  $$

  Unlike the forward grouped GEMM, the ragged dimension (tokens per expert) is the
  *reduction* dimension: every expert's output has the same fixed size, but the amount of
  work behind it depends on how many tokens the router sent to that expert. An expert that
  received no tokens has an all-zero gradient.

*(diagram omitted)*

## Implementation Requirements

- Implement the `solve` function; do not change its signature.

- External libraries are not permitted.

- Write the result into `dW`, laid out as `G` consecutive row-major
      `K × N` matrices.

- `dW` is not zero-initialized; every element must be written, including the
      gradients of experts that received no tokens (which must be 0).

- Any router / gate weighting is already folded into `dY`; do not apply gate weights.

- Use `float32` operands and accumulate in `float32` or better; rounding
      `X` or `dY` to TF32, FP16 or BF16 is outside the tolerance.

## Example

  Input: `G` = 3, `M_total` = 3, `K` = 2, `N` = 2,
  `group_offsets` = `[0, 2, 2, 3]`
  $$
  X = \begin{bmatrix} 1 & 2 \\ 3 & -1 \\ 0 & 4 \end{bmatrix}, \quad
  dY = \begin{bmatrix} 1 & 0 \\ 2 & 1 \\ -1 & 3 \end{bmatrix}
  $$
  Output:
  $$
  dW[0] = \begin{bmatrix} 7 & 3 \\ 0 & -1 \end{bmatrix}, \quad
  dW[1] = \begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix}, \quad
  dW[2] = \begin{bmatrix} 0 & 0 \\ -4 & 12 \end{bmatrix}
  $$

  Expert 0 owns rows 0 and 1, so $dW[0] = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
  \begin{bmatrix} 1 & 0 \end{bmatrix} + \begin{bmatrix} 3 \\ -1 \end{bmatrix}
  \begin{bmatrix} 2 & 1 \end{bmatrix}$. Expert 1 is empty, so its gradient is zero. Expert 2
  owns row 2 only.

## Constraints

- 1 ≤ `G` ≤ 128 (number of experts)

- 1 ≤ `M_total` ≤ 65,536 (total routed rows across all experts)

- 1 ≤ `K`, `N` ≤ 4,096

- `group_offsets[0]` = 0, `group_offsets[G]` = `M_total`,
      and `group_offsets` is non-decreasing; a group may be empty

- `X`, `dY` and `dW` are 32-bit floats;
      `group_offsets` is 32-bit integer

- Values of `X` and `dY` are in the range [-1, 1]

- Performance is measured with `G` = 64, `M_total` = 32,768,
      `K` = 1,024, `N` = 512 (skewed expert loads, two experts empty)

