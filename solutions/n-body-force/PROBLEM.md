# N-body Gravitational Force

> LeetGPU challenge #101 (medium). Statement as published on leetgpu.com; converted from the challenge page.

Given `N` bodies in 3D space, each with a position vector
`(x, y, z)` and a scalar mass, compute the gravitational force acting on each body
due to all other bodies. The softened gravitational force on body `i` is:

$$
\mathbf{F}_i = \sum_{j \neq i} m_j
      \frac{\mathbf{r}_j - \mathbf{r}_i}
           {\left(|\mathbf{r}_j - \mathbf{r}_i|^2 + \varepsilon^2\right)^{3/2}}
$$

where $\varepsilon = 10^{-3}$ is a softening factor that prevents singularities when two
bodies occupy the same position. Positions and forces are stored in row-major order:
`array[i * 3 + k]` is the *k*-th coordinate of body `i`.

*(diagram omitted)*

## Implementation Requirements

- Use only native GPU features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

- The computed force for each body must be written to `forces`

## Example

Input (`N` = 2):

positions:
$$
\begin{bmatrix}
0.0 & 0.0 & 0.0 \\
0.0 & 3.0 & 4.0
\end{bmatrix}
$$
masses:
$$
\begin{bmatrix}
2.0 & 1.0
\end{bmatrix}
$$
Output:

forces:
$$
\begin{bmatrix}
0.000 & 0.024 & 0.032 \\
0.000 & -0.048 & -0.064
\end{bmatrix}
$$

## Constraints

- 1 ≤ `N` ≤ 65,536

- Positions and forces are `float32` arrays of shape `N` × 3 in row-major order

- -10.0 ≤ `positions[i]` ≤ 10.0

- 0.0 < `masses[i]` ≤ 100.0

- Performance is measured with `N` = 8,192

