Given a 2D image of shape `H` × `W` containing 32-bit floating point values,
  compute its integral image (also known as a summed area table). The value at each output position
  `output[i][j]` is the sum of all input values in the rectangle from the top-left corner
  `(0, 0)` to position `(i, j)`, inclusive. All values are stored in row-major order.

## Implementation Requirements

- Use only native features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

- The final result must be stored in `output`

- Read exclusively from `input` and write exclusively to `output` (do not update `input`)

## Example

Input ($3 \times 3$):
$$
\begin{bmatrix}
1.0 & 2.0 & 3.0 \\
4.0 & 5.0 & 6.0 \\
7.0 & 8.0 & 9.0
\end{bmatrix}
$$
Output ($3 \times 3$):
$$
\begin{bmatrix}
1.0 & 3.0 & 6.0 \\
5.0 & 12.0 & 21.0 \\
12.0 & 27.0 & 45.0
\end{bmatrix}
$$
For example, $\text{output}[1][1] = \text{input}[0][0] + \text{input}[0][1] + \text{input}[1][0] + \text{input}[1][1] = 1 + 2 + 4 + 5 = 12$.

## Constraints

- 1 ≤ `H`, `W` ≤ 16,384

- Input values are in the range [-100, 100]

- All values are 32-bit floats

- Performance is measured with `H` = 8,192, `W` = 8,192

