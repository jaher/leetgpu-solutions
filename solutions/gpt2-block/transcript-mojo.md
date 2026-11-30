# Transcript — gpt2-block (Mojo 1.2.0, max.gpu, GB10)

**Problem (#74, hard):** pre-norm GPT-2 block as an atomic-free
kernel pipeline: LN (thread per row, fp64 two-pass), GEMM+bias
(thread per (m,n), fp64 fold), attention (thread per (head,row),
#53 three-pass template over full T, heads as packed-QKV column
slices), GELU tanh, residual adds. Host reference: the same chain
serially in fp64.

## Bugs hit

1. **DeviceBuffer has no `unsafe_offset`** — kernels take Pointer
   args (implicit conversion at enqueue), but slicing the weight
   buffer for the LN gamma/beta needs a raw pointer:
   `wp = dw.unsafe_ptr()` once, then pointer arithmetic.
2. **Same-origin pointer aliasing** — passing `wp` AND
   `wp.unsafe_offset(768)` to the same enqueue_function fails
   ("aliasing values passed mutably to 'args' argument"). Fix: pass
   ONE weight pointer plus Int32 offsets (goff/boff), index inside
   the kernel — the grouped-gemm #99 scalar-param lesson in a new
   form.
3. **Int literals as kernel args** — `2304`/`1536` passed bare are
   Int, which "does not conform to DevicePassable"; every scalar
   kernel arg needs explicit Int32(...).

## Verification

```
$ /tmp/p2env/bin/mojo solutions/gpt2-block/gpt2_block.mojo
case T= 4  kind= 0  ok (bad  0 )
case T= 1  kind= 0  ok (bad  0 )
case T= 64  kind= 1  ok (bad  0 )
gpt2-block mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh gpt2-block --skip-cuda
PASS gpt2-block (triton:PASS pytorch:PASS mojo:PASS )
```
