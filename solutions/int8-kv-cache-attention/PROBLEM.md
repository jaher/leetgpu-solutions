# INT8 KV-Cache Attention

> LeetGPU challenge #96 (medium). Statement as published on leetgpu.com; converted from the challenge page.

Implement decode-phase multi-head attention where the key and value caches are stored as
`int8` with per-token scale factors. This memory layout halves KV-cache bandwidth
versus `float32` and is used in production LLM serving systems such as TensorRT-LLM
and vLLM. Given a query tensor `Q` for a single new token, `int8` key cache
`K_int8`, `int8` value cache `V_int8`, and per-token scales
`k_scale` and `v_scale`, dequantize the caches and compute scaled
dot-product attention to produce `output`. All non-integer tensors use
`float32`.

## Implementation Requirements

- Implement the function `solve(Q, K_int8, V_int8, k_scale, v_scale, output, num_heads, seq_len, head_dim)`.

- Do not change the function signature or use external libraries beyond the standard GPU frameworks.

- Write the result into the provided `output` buffer.

- Dequantize using per-token scales: `K_float[h, s, d] = K_int8[h, s, d] × k_scale[h, s]` (and analogously for V).

- Use scaled dot-product attention with scale factor `1 / sqrt(head_dim)` and a softmax over the sequence dimension.

## Example

With `num_heads` = 1, `seq_len` = 3, `head_dim` = 4:

**Input:**

$Q$ (1×4):
$$
\begin{bmatrix} 1 & 1 & 1 & 1 \end{bmatrix}
$$
$K\_int8$ (1×3×4):
$$
\begin{bmatrix} 10 & 0 & 0 & 0 \\ 0 & 10 & 0 & 0 \\ 0 & 0 & 10 & 0 \end{bmatrix}
$$
$k\_scale$ (1×3): $\begin{bmatrix} 0.1 & 0.1 & 0.1 \end{bmatrix}$
   ⇒ 
$K\_float$ (1×3×4):
$$
\begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}
$$
$V\_int8$ (1×3×4):
$$
\begin{bmatrix} 10 & 20 & 30 & 40 \\ 50 & 60 & 70 & 80 \\ 90 & 100 & 110 & 120 \end{bmatrix}
$$
$v\_scale$ (1×3): $\begin{bmatrix} 0.1 & 0.1 & 0.1 \end{bmatrix}$
   ⇒ 
$V\_float$ (1×3×4):
$$
\begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \end{bmatrix}
$$

Scores = $Q \cdot K\_float^T / \sqrt{4}$ = $\begin{bmatrix} 0.5 & 0.5 & 0.5 \end{bmatrix}$,
so *softmax* weights = $\begin{bmatrix} 1/3 & 1/3 & 1/3 \end{bmatrix}$.

**Output** (1×4):
$$
\begin{bmatrix} 5.00 & 6.00 & 7.00 & 8.00 \end{bmatrix}
$$

## Constraints

- 1 ≤ `num_heads` ≤ 64

- 1 ≤ `seq_len` ≤ 32,768

- 8 ≤ `head_dim` ≤ 256; `head_dim` is a multiple of 8

- `K_int8` and `V_int8` values are in $[-128, 127]$

- All scale values are positive `float32`

- Performance is measured with `num_heads` = 32, `seq_len` = 8,192, `head_dim` = 128

