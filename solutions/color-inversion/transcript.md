# Transcript — Color Inversion (LeetGPU #7, easy)

*Reconstructed from the session's harness output and git history (commit
70e325b).*

## Goal

LeetGPU challenge 7: invert an RGBA/BGRA uint8 image **in place** — for each
pixel, `RGB ← 255 − RGB`, alpha byte untouched. Buffer is
`height*width*4` bytes; signature:

```c
extern "C" void solve(unsigned char* image, int width, int height);
```

In-place (marked "inout" upstream). Tolerance atol=rtol=1e-5 (integer data →
exact equality expected).

## Design

One thread per pixel (not per byte): thread i owns bytes `4i..4i+3` and
inverts the first three. 256 threads/block, grid `(w*h+255)/256`. The alpha
skip is the only subtlety — inverting all four bytes fails the test.

Note the upstream signature is `unsigned char*` (ctypes `c_ubyte`) while the
starter says `unsigned char* image` — same thing. One thread per pixel also
avoids the divergence a per-byte kernel would have (every 4th thread doing
nothing).

## Development

```
$ ./harness/test.sh color-inversion
== color-inversion
PASS
```

First try. The harness fills the buffer with random bytes (mt19937), builds
the expected output on the CPU (`255 - x` for channels 0–2, passthrough for
channel 3), runs solve, downloads, and compares byte-for-byte. Shapes: 1×1,
1×2, 2×2, 1×3, 4×4, 3×5, 64×64, 64×32, 257×131, 4096×5120 — including odd
sizes (257×131) for the tail guard.

## Verification

```
$ ./harness/test.sh color-inversion
== color-inversion
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- "inout" changes the contract: the harness snapshot for the reference must
  be taken *before* `solve` runs (it is — the CPU reference is built from a
  host copy made before the launch). A solution that assumed it could re-read
  the pristine input afterwards would still work here since the reference
  never touches the device buffer.
- `255 - x` on uint8 is exact; there is no rounding or tolerance subtlety.
- One-thread-per-pixel vs. one-thread-per-byte: per-byte would need
  `if (i % 4 != 3)` divergence; per-pixel keeps threads uniform and does
  3 bytes of work each — the better shape even for this trivial task.
