# Layer Normalization

> LeetGPU challenge #113 (medium). Statement as published on leetgpu.com; converted from the challenge page.

Implement the forward pass of layer normalization for a 2D input tensor. Given an input tensor of shape [N, C] where N is the batch size and C is the number of features, normalize each sample independently across its C features, then apply learnable scale (`weight`) and shift (`bias`) parameters. Layer normalization is a core building block of transformer architectures.

For each sample $i$, layer normalization computes:
$$
\begin{align}
\mu_i &= \frac{1}{C} \sum_{j=0}^{C-1} x_{i,j} \\
\sigma_i^2 &= \frac{1}{C} \sum_{j=0}^{C-1} (x_{i,j} - \mu_i)^2 \\
y_{i,j} &= \text{weight}_j \cdot \frac{x_{i,j} - \mu_i}{\sqrt{\sigma_i^2 + \varepsilon}} + \text{bias}_j
\end{align}
$$

*(diagram omitted)*

## Implementation Requirements

- Use only native features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

- The final result must be stored in the `output` tensor

## Example

Input:

$\text{input}$ (N=2, C=4):
$$
\begin{bmatrix}
1.0 & 2.0 & 3.0 & 4.0 \\
-1.0 & 0.0 & 0.0 & 1.0
\end{bmatrix}
$$
$\text{weight}$:
$$
\begin{bmatrix}
1.0 & 1.0 & 1.0 & 1.0
\end{bmatrix}
$$
$\text{bias}$:
$$
\begin{bmatrix}
0.0 & 0.0 & 0.0 & 0.0
\end{bmatrix}
$$
$\varepsilon$ = 1e-5

Output:

$\text{output}$ (N=2, C=4):
$$
\begin{bmatrix}
-1.3416 & -0.4472 & 0.4472 & 1.3416 \\
-1.4142 & 0.0 & 0.0 & 1.4142
\end{bmatrix}
$$

## Constraints

- 1 ≤ `N` ≤ 65,536

- 1 ≤ `C` ≤ 4,096

- `eps` = 1e-5

- Input values are in the range [-100.0, 100.0]

- Weight values are in the range [0.1, 10.0]

- Bias values are in the range [-10.0, 10.0]

- Performance is measured with `N` = 65,536, `C` = 512

