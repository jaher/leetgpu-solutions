# Fused QKV Projection with RoPE and KV Cache Update

> LeetGPU challenge #115 (medium). Statement as published on leetgpu.com; converted from the challenge page.

Implement the fused **QKV projection + rotary embedding + KV-cache update** that
every LLaMA-style attention layer runs at the start of a decoding step. A batch of
`B` sequences each contribute a single new token, whose hidden state is row
`b` of `x` (shape `[B, d_model]`). One fused weight matrix
`W_qkv` (shape `[d_model, (H_q + 2 × H_kv) × D]`) produces the
query, key, and value projections in a single matrix multiply. Rotary positional embeddings are
applied to the query and key (never to the value), and the rotated key and the value are written
into the slot `positions[b]` of the paged KV cache. All tensors are
`float32` except `positions`, which is `int32`.

For each sequence `b`, let `qkv = x[b] × W_qkv`. The first
`H_q × D` values of `qkv` are the query heads, the next
`H_kv × D` values are the key heads, and the last `H_kv × D`
values are the value heads (grouped-query attention uses `H_kv ≤ H_q`). Each group
is reshaped row-major into `[heads, D]`.

Rotation uses the precomputed table `cos_sin_cache` of shape
`[S_max, D]`, whose row `p` stores `D/2` cosines followed by
`D/2` sines. With `p = positions[b]`,
`c = cos_sin_cache[p, 0 : D/2]` and `s = cos_sin_cache[p, D/2 : D]`, the
rotate-half transform of a head vector `t` of length `D` is:

$ \text{RoPE}(t)_{j} = t_{j}\,c_{j} - t_{j + D/2}\,s_{j}, \qquad
     \text{RoPE}(t)_{j + D/2} = t_{j + D/2}\,c_{j} + t_{j}\,s_{j}, \qquad 0 \le j < D/2 $

The outputs are then, for every sequence `b`, every query head `hq`, and
every KV head `h`:

$ \text{Q_out}[b, hq, :] = \text{RoPE}(q[b, hq, :]) $

$ \text{K_cache}[b, h, \text{positions}[b], :] = \text{RoPE}(k[b, h, :]), \qquad
     \text{V_cache}[b, h, \text{positions}[b], :] = v[b, h, :] $

Every other slot of `K_cache` and `V_cache` must keep the value it had on
entry.

*(diagram omitted)*

## Implementation Requirements

- Use only native features (external libraries are not permitted)

- The `solve` function signature must remain unchanged

-
The rotated queries must be stored in `Q_out`, and the rotated keys and the values
must be written in place into `K_cache` and `V_cache`

## Example

**Input:** `B` = 1, `d_model` = 2, `H_q` = 1,
`H_kv` = 1, `D` = 2, `S_max` = 2

$x$ ($1 \times 2$):
$$
x = \begin{bmatrix} 1.0 & 0.0 \end{bmatrix}
$$
$W_\text{qkv}$ ($2 \times 6$):
$$
W_\text{qkv} =
\begin{bmatrix}
1.0 & 0.0 & 0.0 & 1.0 & 1.0 & 1.0 \\
0.0 & 1.0 & 1.0 & 0.0 & 2.0 & 2.0
\end{bmatrix}
$$
$\text{cos_sin_cache}$ ($2 \times 2$):
$$
\text{cos_sin_cache} =
\begin{bmatrix} 1.0 & 0.0 \\ 0.5403023 & 0.8414710 \end{bmatrix}
$$
$\text{positions} = \begin{bmatrix} 1 \end{bmatrix}$, and $K_\text{cache}$,
$V_\text{cache}$ (each $1 \times 1 \times 2 \times 2$) start filled with zeros.

Intermediate steps: the fused projection gives
$$
qkv = x \cdot W_\text{qkv} = \begin{bmatrix} 1.0 & 0.0 & 0.0 & 1.0 & 1.0 & 1.0 \end{bmatrix}
$$
so $q = \begin{bmatrix} 1.0 & 0.0 \end{bmatrix}$,
$k = \begin{bmatrix} 0.0 & 1.0 \end{bmatrix}$,
$v = \begin{bmatrix} 1.0 & 1.0 \end{bmatrix}$. With
$\text{positions}[0] = 1$ we read $c = 0.5403023$, $s = 0.8414710$, giving
$$
\text{RoPE}(q) = \begin{bmatrix} 0.5403023 & 0.8414710 \end{bmatrix}, \qquad
\text{RoPE}(k) = \begin{bmatrix} -0.8414710 & 0.5403023 \end{bmatrix}
$$

**Output:**
$$
\text{Q_out}[0] = \begin{bmatrix} 0.5403023 & 0.8414710 \end{bmatrix}
$$
$$
\text{K_cache}[0, 0] = \begin{bmatrix} 0.0 & 0.0 \\ -0.8414710 & 0.5403023 \end{bmatrix},
\qquad
\text{V_cache}[0, 0] = \begin{bmatrix} 0.0 & 0.0 \\ 1.0 & 1.0 \end{bmatrix}
$$
Slot `0` of both caches is untouched; only slot `1` is written.

## Constraints

- 1 ≤ `B` ≤ 1,024

- 1 ≤ `d_model` ≤ 8,192

- 1 ≤ `H_kv` ≤ `H_q` ≤ 128, and `H_q` is a multiple of `H_kv`

- `D` is even, 2 ≤ `D` ≤ 128

- 1 ≤ `S_max` ≤ 4,096

- 0 ≤ `positions[b]` < `S_max` for every `b`

- `positions` is `int32`; every other tensor is `float32`

- Values of `x`, `W_qkv`, `K_cache`, and `V_cache` are in the range [-10, 10]

-
Performance is measured with `B` = 64, `d_model` = 4,096,
`H_q` = 32, `H_kv` = 8, `D` = 128,
`S_max` = 2,048

## References

-
Su et al.,
RoFormer: Enhanced Transformer with Rotary Position Embedding
(arXiv:2104.09864) — introduces rotary positional embeddings.

-
Ainslie et al.,
GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints
(arXiv:2305.13245) — the grouped-query layout that makes `H_kv` smaller than `H_q`.

