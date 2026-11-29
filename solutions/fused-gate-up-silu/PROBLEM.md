Implement the fused **gate-up projection with SiLU** used in every LLaMA / Mistral
  SwiGLU MLP block. A packed weight `W_gate_up` of shape `[H, 2I]` produces
  both the gate and up projections in one matrix multiply; the gate half is passed through
  SiLU and multiplied element-wise by the up half. Production CuTe / CUTLASS kernels fuse the
  SiLU-and-mul into the GEMM epilogue so the `2I`-wide intermediate never lands in
  HBM. All tensors are `float32`.

*(diagram omitted)*

## Implementation Requirements

  Implement `solve(x, W_gate_up, output, M, H, I)`:

- `x`: shape `(M, H)`, the token hidden states

- `W_gate_up`: shape `(H, 2I)`, packed gate and up weights laid out
    row-major so columns `[0, I)` are `W_gate` and columns
    `[I, 2I)` are `W_up`

- `output`: shape `(M, I)`

  For every token $m$ and channel $i$:
  $$
  g_{m,i} = \sum_{h=0}^{H-1} x_{m,h}\, W\_gate\_up_{h,i}, \qquad
  u_{m,i} = \sum_{h=0}^{H-1} x_{m,h}\, W\_gate\_up_{h,\,I+i}
  $$
  $$
  output_{m,i} = \mathrm{SiLU}(g_{m,i}) · u_{m,i}
  = \frac{g_{m,i}}{1 + e^{-g_{m,i}}} · u_{m,i}
  $$

- Use only native features of the framework you choose (no external libraries); keep the function signature unchanged

- Write the result into `output`; every entry of `output` must be written

- Accumulate the GEMM in `float32` or better; reduced-precision (TF32/FP16) products of `x` and `W_gate_up` exceed the tolerance on the larger tests

## Example

  Input: `M` = 2, `H` = 2, `I` = 2,
  `x` = identity, `W_gate_up` = identity on both the gate and up halves:
  $$
  x = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad
  W\_gate\_up = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix}
  $$
  So the GEMM yields `gate = up = I`. With $\mathrm{SiLU}(1) = \sigma(1) \approx 0.731059$
  and $\mathrm{SiLU}(0) = 0$:
  $$
  output = \begin{bmatrix} 0.731059 & 0 \\ 0 & 0.731059 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `M` ≤ 8,192

- 1 ≤ `H` ≤ 8,192

- 1 ≤ `I` ≤ 16,384

- Inputs are drawn from a normal distribution; `x` and `W_gate_up` may be scaled so gate values reach about ±20

- Performance is measured with `M` = 4,096, `H` = 4,096, `I` = 11,008 (Llama-3-8B-style gate-up widths)

