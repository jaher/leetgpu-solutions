# Transcript — radix-sort (Mojo 1.2.0, max.gpu, GB10)

**Problem (#36, hard):** ascending uint32 sort, out-of-place. The
sorting #15 three-kernel structure (count/scan/scatter, atomic-free,
CONTIGUOUS thread chunks — the strided-ownership stability lesson)
with bare integer keys; keys pass through bit-exact as Int32
(shifts/masks only).

## Bugs hit

1. **comptime T declared after first use** — moved above the buffer
   declarations.
2. **Int32/Int shift mismatch**: `src_buf[i] >> shift` with an Int
   shift fails (`value passed to 'rhs' cannot be converted from
   'Int' to 'Int32'`) — shift typed Int32; and `dst_buf[cnt[d]]`
   needs `Int(cnt[d])` as the index (Int32 not accepted as
   `__getitem__` idx).
3. **Sign-flip XOR in the host reference** (the conceptual one): the
   first draft transformed keys with `k ^ 0x80000000` "to get
   unsigned order" — but the LSD counting sort with byte extraction
   `(k >> shift) & 255` already sorts RAW int32 keys in UNSIGNED
   order (bytes are bytes; the arithmetic >> sign extension is
   erased by the mask). The XOR actually CONVERTS unsigned order to
   signed order, so the reference sorted [0x80000000, 0xFFFFFFFF,
   ...] first and every extreme-case element mismatched. Verified by
   re-running the same logic in Python before touching the Mojo.
   Fix: no transform on either side.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/radix-sort/radix_sort.mojo
case N= 15  kind= 0  ok (bad  0 )
case N= 7  kind= 1  ok (bad  0 )
case N= 4097  kind= 2  ok (bad  0 )
case N= 10000  kind= 2  ok (bad  0 )
case N= 10000  kind= 3  ok  (bad  0 )
radix-sort mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh radix-sort --skip-cuda
PASS radix-sort (triton:PASS pytorch:PASS mojo:PASS )
```
