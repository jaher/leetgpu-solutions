Implement causal **sliding window attention with logit soft-capping** and grouped
  query attention, as used in the local attention layers of Gemma 2. Each query attends only to
  itself and the previous `window_size - 1` tokens, and every attention score is
  squashed by `softcap · tanh(score / softcap)` before the softmax. Several query
  heads share each key/value head. All tensors are `float32`.

*(diagram omitted)*

## Implementation Requirements

  Implement `solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, head_dim, window_size, softcap)`:

- `Q`: shape `(num_q_heads, seq_len, head_dim)`, queries

- `K`, `V`: shape `(num_kv_heads, seq_len, head_dim)`, keys and values

- `output`: shape `(num_q_heads, seq_len, head_dim)`, the attention output

- `window_size`: number of keys each query can see, counting itself; `softcap`: the logit cap

  Query head `h` uses key/value head `g = h / (num_q_heads / num_kv_heads)` (integer division), so consecutive query heads share a key/value head.
  For query position `i` and key position `j`:
  $$
  s_{ij} = \text{softcap} \cdot \tanh\!\left(\frac{Q_h[i] \cdot K_g[j]}{\sqrt{head\_dim}\;\text{softcap}}\right),
  \qquad j \in \mathcal{W}(i) = \{\, j : \max(0,\, i - window\_size + 1) \le j \le i \,\}
  $$
  $$
  output_h[i] = \sum_{j \in \mathcal{W}(i)} \frac{e^{s_{ij}}}{\sum_{j' \in \mathcal{W}(i)} e^{s_{ij'}}}\, V_g[j]
  $$
  The `1/sqrt(head_dim)` scale is applied before the cap. Keys outside the window
  (later tokens, or tokens more than `window_size - 1` positions back) get zero weight.
  If `window_size` ≥ `seq_len` this is ordinary causal attention with soft-capping.

- Use only native features of the framework you choose (no external libraries); keep the function signature unchanged

- Write the result into `output`; every entry of `output` must be written

- Accumulate dot products and the softmax in `float32` or better

## Example

  Input: `num_q_heads` = 2, `num_kv_heads` = 1, `seq_len` = 3,
  `head_dim` = 2, `window_size` = 2, `softcap` = 1.0:
  $$
  Q_0 = \begin{bmatrix} 2 & 0 \\ 0 & 2 \\ 2 & 2 \end{bmatrix},
  \quad
  Q_1 = \begin{bmatrix} -2 & 0 \\ 0 & -2 \\ 2 & -2 \end{bmatrix},
  \quad
  K_0 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & -1 \end{bmatrix},
  \quad
  V_0 = \begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{bmatrix}
  $$
  Output:
  $$
  output_0 = \begin{bmatrix} 1.0000000 & 2.0000000 \\ 2.4171138 & 3.4171138 \\ 3.5828862 & 4.5828862 \end{bmatrix},
  \quad
  output_1 = \begin{bmatrix} 1.0000000 & 2.0000000 \\ 1.5828862 & 2.5828862 \\ 4.7355490 & 5.7355485 \end{bmatrix}
  $$
  Row 2 of each head sees only keys 1 and 2, because key 0 is outside the window of size 2.

## Constraints

- All tensors are `float32`

- 1 ≤ `num_kv_heads` ≤ `num_q_heads` ≤ 32, and `num_q_heads` is divisible by `num_kv_heads`

- 1 ≤ `seq_len` ≤ 4,096; 1 ≤ `head_dim` ≤ 128

- 1 ≤ `window_size` ≤ 8,192 (it may exceed `seq_len`)

- 0 < `softcap` ≤ 50.0

- Performance is measured with `num_q_heads` = 16, `num_kv_heads` = 4, `seq_len` = 4,096, `head_dim` = 64, `window_size` = 1,024, `softcap` = 10.0

