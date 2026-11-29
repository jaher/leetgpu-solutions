Implement attention score computation against a
  TurboQuant-compressed
  KV cache. TurboQuant compresses each key vector to `uint8` codebook indices plus a 1-bit
  residual correction (QJL), reducing KV cache memory by up to 6x. Your task: dequantize the
  compressed keys and compute dot-product attention scores against full-precision queries.

  **How this differs from INT8 KV-Cache Attention:** that challenge stores each key/value
  as plain per-token `int8`, so dequantization is a single elementwise multiply
  (`K_int8 × k_scale`). Here, each key was first multiplied by a random orthogonal
  rotation $\Pi$ and then quantized coordinate-wise to a shared low-bit codebook of `C`
  centroids (e.g. `C` = 16 is 4 bits per coordinate, each index stored in a
  `uint8`), plus a 1-bit sign sketch of the quantization residual. Dequantizing therefore
  requires a codebook lookup, undoing the rotation with a $D \times D$ matrix product, and adding
  a projected residual correction. Only the raw scores $Q \tilde{K}^T$ are produced (no
  $1/\sqrt{D}$ scaling, softmax, or value cache).

  **Background - how the keys were compressed** (Not part of the challenge):

1. **Rotate**: multiply key by orthogonal matrix $\Pi$: $\;y = \Pi \cdot K$. This makes each
    coordinate follow a Beta distribution, so a single fixed codebook works for all coordinates.

2. **Scalar quantize**: replace each coordinate of $y$ with the index of its nearest
    codebook centroid $\rightarrow K_\text{idx}$ (`uint8`).

3. **Residual correction**: MSE quantization loses information. Compute the residual
    $r = K - \tilde{K}_\text{mse}$, then store:

- $\sigma = \text{sign}(S_\text{mat} \cdot r) \in \{-1,+1\}^D$ - direction (`int8`)

- $\gamma = \|r\|_2$ - magnitude (`float32` scalar per key)

    where $S_\text{mat} \in \mathbb{R}^{D \times D}$ is a random Gaussian projection matrix.

  **What you compute** - dequantize and score:

1. **MSE dequantize**: look up centroids, undo the rotation:
    $$\tilde{K}_\text{mse} = \text{codebook}[K_\text{idx}] \cdot \Pi$$

2. **Residual dequantize**: reconstruct the residual correction:
    $$\tilde{K}_\text{res} = \frac{\sqrt{\pi/2}}{D} \cdot \gamma \cdot \sigma \cdot S_\text{mat}$$
    The $\sqrt{\pi/2}/D$ constant corrects for the distortion introduced by taking signs.

3. **Combine**:
    $\tilde{K} = \tilde{K}_\text{mse} + \tilde{K}_\text{res}$

4. **Dot product**:
    $\text{scores}_{b,s} = Q_b \cdot \tilde{K}_s$

  The residual correction makes the inner product **unbiased**:
  $\mathbb{E}[\langle Q, \tilde{K} \rangle] = \langle Q, K \rangle$.

## Implementation Requirements

- The `solve` function signature must remain unchanged.

- Use only native features (no external libraries).

- Store the result in `scores` as `float32`.

## Example

  Input: $B=2,\; S=3,\; D=2,\; C=4$, with $\Pi = I$, $S_\text{mat} = I$, $\gamma = \mathbf{0}$ (residual correction disabled),
  $\sigma = \mathbf{1}$ (all +1):

  $Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$,
  $K_\text{idx} = \begin{bmatrix} 0 & 3 \\ 1 & 2 \\ 3 & 0 \end{bmatrix}$,
  codebook $= [-0.75,\; -0.25,\; 0.25,\; 0.75]$

  Step 1 - MSE lookup and rotate back ($\Pi = I$):
  $$
  \tilde{K}_\text{mse} = \begin{bmatrix} -0.75 & 0.75 \\ -0.25 & 0.25 \\ 0.75 & -0.75 \end{bmatrix}
  $$
  Step 2 - Residual correction is zero ($\gamma = 0$), so $\tilde{K} = \tilde{K}_\text{mse}$.

  Output:
  $$
  \text{scores} = Q \cdot \tilde{K}^T = \begin{bmatrix} -0.75 & -0.25 & 0.75 \\ 0.75 & 0.25 & -0.75 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `B` ≤ 32

- 1 ≤ `S` ≤ 65,536

- 1 ≤ `D` ≤ 256

- 2 ≤ `C` ≤ 256

- $\Pi$ is orthogonal ($\Pi^T \Pi = I$)

- `S_mat` has i.i.d. $\mathcal{N}(0,1)$ entries

- `gamma` has shape $[S]$ (one $\ell_2$ norm per key vector, `float32`)

- `qjl_signs` ($\sigma$) values are in $\{-1, +1\}$ (`int8`)

- `K_idx` values are in $[0, C)$ (`uint8`)

- All floating-point inputs are `float32`

- Performance is measured with `B` = 32, `S` = 32,768, `D` = 128, `C` = 16

