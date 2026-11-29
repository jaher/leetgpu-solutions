Implement the attention step of a **chunked-prefill** LLM serving batch over a
  **paged KV cache** with grouped-query attention (GQA). Each sequence in the batch
  contributes a chunk of its newest `q_len` query tokens: a decode step (`q_len` = 1),
  a fresh prompt, or the next chunk of a long prompt. The keys and values for all
  `context_lens[s]` tokens of sequence `s` (including the chunk itself, already
  appended) live in fixed-size blocks scattered through a shared cache pool and are located through
  `block_table`. Every query token attends causally to its own sequence's cache. All tensors
  are `float32` except the index tensors, which are `int32`.

*(diagram omitted)*

## Implementation Requirements

  Implement `solve(Q, K_cache, V_cache, block_table, context_lens, cu_seqlens_q, output, num_seqs,
  total_q, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq)`:

- `Q`: shape `(total_q, num_q_heads, head_dim)`, the query chunks of all sequences packed back to back

- `K_cache`, `V_cache`: shape `(num_blocks, block_size, num_kv_heads, head_dim)`, the shared paged cache pool

- `block_table`: shape `(num_seqs, max_blocks_per_seq)`; `block_table[s, j]` is the physical block holding logical block `j` of sequence `s`

- `context_lens`: shape `(num_seqs,)`, the number of cached tokens of each sequence, including its chunk

- `cu_seqlens_q`: shape `(num_seqs + 1,)`, with `cu_seqlens_q[0]` = 0; rows `cu_seqlens_q[s]` to `cu_seqlens_q[s + 1] - 1` of `Q` and `output` belong to sequence `s`, so `q_len[s] = cu_seqlens_q[s + 1] - cu_seqlens_q[s]`

- `output`: shape `(total_q, num_q_heads, head_dim)`

  For sequence $s$ with $L = \text{context_lens}[s]$ and $n = \text{q_len}[s]$, query token $i$
  (row $\text{cu_seqlens_q}[s] + i$) has position $p_i = L - n + i$. For query head $h$, with
  $g = h \,/\, (\text{num_q_heads} / \text{num_kv_heads})$ (integer division):
  $$
  \text{scores}[t] = \frac{Q[i, h] \cdot K_{s}[t, g]}{\sqrt{\text{head_dim}}}, \quad 0 \le t \le p_i
  $$
  $$
  \text{output}[i, h] = \sum_{t=0}^{p_i} \text{softmax}(\text{scores})[t] \, V_{s}[t, g]
  $$
  where $K_s[t]$ is `K_cache[block_table[s, t / block_size], t % block_size]` (and likewise for
  $V_s$). Keys after $p_i$ are masked out.

- Use only native features of the framework you choose (no external libraries); keep the function signature unchanged

- Write the result into `output`; every row of `output` must be written

- Compute scores and accumulate in `float32` or better; reduced-precision (TF32/FP16) products of `Q` and `K` exceed the tolerance

## Example

  Input: `num_seqs` = 1, `total_q` = 2, `num_q_heads` = 2,
  `num_kv_heads` = 1, `head_dim` = 2, `block_size` = 2,
  `max_blocks_per_seq` = 2, `context_lens` = [3], `cu_seqlens_q` = [0, 2],
  `block_table` = [[2, 0]]

  The chunk is the last 2 of 3 tokens, so query 0 is at position 1 and query 1 is at position 2. Logical
  block 0 (positions 0, 1) is physical block 2 and logical block 1 (position 2) is physical block 0. Physical
  block 1 and slot 1 of block 0 are unused and hold 9s. Both query heads share KV head 0:
  $$
  K_s = \begin{bmatrix} 1 & 0 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad
  V_s = \begin{bmatrix} 3 & 0 \\ 0 & 3 \\ 3 & 3 \end{bmatrix}
  $$
  $$
  Q[0] = \begin{bmatrix} 0 & 0 \\ 2 & 0 \end{bmatrix}, \quad
  Q[1] = \begin{bmatrix} 0 & 0 \\ 2 & 0 \end{bmatrix} \quad \text{(rows are heads 0 and 1)}
  $$

  Query 0 sees keys 0 and 1 only. Head 0 has scores $[0, 0]$; head 1 has scores
  $[\sqrt{2}, \sqrt{2}]$. Both average $V_0, V_1$ uniformly to $[1.5, 1.5]$. Query 1 sees keys 0 to 2.
  Head 0 gives the uniform mean $[2, 2]$. Head 1 has scores $[\sqrt{2}, \sqrt{2}, 0]$ and weights
  $[0.4458, 0.4458, 0.1084]$, giving $[1.6626, 1.6626]$:
  $$
  \text{output}[0] = \begin{bmatrix} 1.5 & 1.5 \\ 1.5 & 1.5 \end{bmatrix}, \quad
  \text{output}[1] = \begin{bmatrix} 2.0 & 2.0 \\ 1.6626 & 1.6626 \end{bmatrix}
  $$

## Constraints

- 1 ≤ `num_seqs` ≤ 64

- 1 ≤ `q_len[s]` ≤ `context_lens[s]` ≤ 8,192 for every sequence; `total_q` = `cu_seqlens_q[num_seqs]` ≤ 8,192

- 1 ≤ `num_kv_heads` ≤ `num_q_heads` ≤ 64, and `num_q_heads` is a multiple of `num_kv_heads`

- 2 ≤ `head_dim` ≤ 256, `head_dim` is even

- 1 ≤ `block_size` ≤ 64, `block_size` is a power of 2

- `max_blocks_per_seq` = `ceil(max(context_lens) / block_size)`; entries `block_table[s, j]` with `j ≥ ceil(context_lens[s] / block_size)` are padding and must be ignored, and slots past `context_lens[s]` in a sequence's last block hold unrelated data

- Physical blocks are scattered arbitrarily through the pool, and the pool holds blocks that belong to no sequence

- Inputs are drawn from a standard normal distribution; `Q` may be scaled so that scores reach about ±100

- Performance is measured with `num_seqs` = 32 (4 prefill chunks with `q_len` = 512 and `context_lens` = 512, 1,536, 2,560, 4,096, plus 28 decode sequences with `q_len` = 1 and `context_lens` = 1,024 to 4,480 in steps of 128), `total_q` = 2,076, `num_q_heads` = 32, `num_kv_heads` = 8, `head_dim` = 128, `block_size` = 16

