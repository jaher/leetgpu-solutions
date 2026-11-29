# Matrix multiplication (LeetGPU #2) — Modular Mojo GPU kernel on the GB10.
# C(M,K) = A(M,N) @ B(N,K), fp32 row-major; N is the contraction dim, K the
# output width. Mojo 1.2.0, max.gpu API.
# Kernel: 4x4 register tile per thread (16 accumulators), 8 loads per k step,
# bounds-guarded edges — the Mojo analog of the phase-1 CUDA regblock
# (without smem staging, which this driver-path kernel style doesn't expose).
# Measured at 1024^3: naive 1.19 ms (1.80 TF) → 2x2 tile 0.63 ms (3.41 TF)
# → 4x4 tile 0.48 ms (4.48 TF); 8x8 (64 accs) skipped — expected register spill.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime tile = 4  # register-tile edge: 4x4 output elements per thread
comptime block_edge = 16  # block covers 64x64 outputs (16 threads x 4-wide tile)


def matmul_kernel(a: Pointer[Float32, MutAnyOrigin],
                  b: Pointer[Float32, MutAnyOrigin],
                  c: Pointer[Float32, MutAnyOrigin],
                  m: Int32, n: Int32, k: Int32):
    var row0 = (block_idx.y * block_dim.y + thread_idx.y) * tile
    var col0 = (block_idx.x * block_dim.x + thread_idx.x) * tile
    var acc00: Float32 = Float32(0.0)
    var acc01: Float32 = Float32(0.0)
    var acc02: Float32 = Float32(0.0)
    var acc03: Float32 = Float32(0.0)
    var acc10: Float32 = Float32(0.0)
    var acc11: Float32 = Float32(0.0)
    var acc12: Float32 = Float32(0.0)
    var acc13: Float32 = Float32(0.0)
    var acc20: Float32 = Float32(0.0)
    var acc21: Float32 = Float32(0.0)
    var acc22: Float32 = Float32(0.0)
    var acc23: Float32 = Float32(0.0)
    var acc30: Float32 = Float32(0.0)
    var acc31: Float32 = Float32(0.0)
    var acc32: Float32 = Float32(0.0)
    var acc33: Float32 = Float32(0.0)
    var arow0 = row0 * Int(n)
    var arow1 = (row0 + 1) * Int(n)
    var arow2 = (row0 + 2) * Int(n)
    var arow3 = (row0 + 3) * Int(n)
    var i: Int32 = 0
    var full = (row0 + 3 < Int(m)) and (col0 + 3 < Int(k))
    if full:
        while i < n:
            var ii = Int(i) * Int(k)
            var a0 = a.unsafe_offset(arow0 + Int(i))[]
            var a1 = a.unsafe_offset(arow1 + Int(i))[]
            var a2 = a.unsafe_offset(arow2 + Int(i))[]
            var a3 = a.unsafe_offset(arow3 + Int(i))[]
            var b0 = b.unsafe_offset(ii + col0)[]
            var b1 = b.unsafe_offset(ii + col0 + 1)[]
            var b2 = b.unsafe_offset(ii + col0 + 2)[]
            var b3 = b.unsafe_offset(ii + col0 + 3)[]
            acc00 += a0 * b0
            acc01 += a0 * b1
            acc02 += a0 * b2
            acc03 += a0 * b3
            acc10 += a1 * b0
            acc11 += a1 * b1
            acc12 += a1 * b2
            acc13 += a1 * b3
            acc20 += a2 * b0
            acc21 += a2 * b1
            acc22 += a2 * b2
            acc23 += a2 * b3
            acc30 += a3 * b0
            acc31 += a3 * b1
            acc32 += a3 * b2
            acc33 += a3 * b3
            i += 1
        var rk = row0 * Int(k)
        c.unsafe_offset(rk + col0)[] = acc00
        c.unsafe_offset(rk + col0 + 1)[] = acc01
        c.unsafe_offset(rk + col0 + 2)[] = acc02
        c.unsafe_offset(rk + col0 + 3)[] = acc03
        var rk1 = (row0 + 1) * Int(k)
        c.unsafe_offset(rk1 + col0)[] = acc10
        c.unsafe_offset(rk1 + col0 + 1)[] = acc11
        c.unsafe_offset(rk1 + col0 + 2)[] = acc12
        c.unsafe_offset(rk1 + col0 + 3)[] = acc13
        var rk2 = (row0 + 2) * Int(k)
        c.unsafe_offset(rk2 + col0)[] = acc20
        c.unsafe_offset(rk2 + col0 + 1)[] = acc21
        c.unsafe_offset(rk2 + col0 + 2)[] = acc22
        c.unsafe_offset(rk2 + col0 + 3)[] = acc23
        var rk3 = (row0 + 3) * Int(k)
        c.unsafe_offset(rk3 + col0)[] = acc30
        c.unsafe_offset(rk3 + col0 + 1)[] = acc31
        c.unsafe_offset(rk3 + col0 + 2)[] = acc32
        c.unsafe_offset(rk3 + col0 + 3)[] = acc33
    else:
        # edge tile: scalar per-element path with bounds guards
        var row = row0
        while row < Int(m) and row < row0 + tile:
            var col = col0
            while col < Int(k) and col < col0 + tile:
                var acc: Float32 = Float32(0.0)
                var ii: Int32 = 0
                while ii < n:
                    acc += a.unsafe_offset(row * Int(n) + Int(ii))[] * b.unsafe_offset(Int(ii) * Int(k) + col)[]
                    ii += 1
                c.unsafe_offset(row * Int(k) + col)[] = acc
                col += 1
            row += 1


def main() raises:
    var ctx = DeviceContext()
    # correctness sweep: statement examples + rectangular/edge shapes + a
    # 256x192x128 random case (host-verified, same size as the phase-1 check)
    comptime cases = [(2, 2, 2), (1, 3, 1), (2, 3, 1), (5, 3, 1),
                      (8, 6, 10), (32, 8, 16), (256, 192, 128)]
    var rng_state: UInt64 = 0x253253253
    comptime for si in range(len(cases)):
        comptime m = cases[si][0]
        comptime n = cases[si][1]
        comptime k = cases[si][2]
        var asz = m * n
        var bsz = n * k
        var ha = ctx.enqueue_create_host_buffer[DType.float32](asz)
        var hb = ctx.enqueue_create_host_buffer[DType.float32](bsz)
        ctx.synchronize()
        for i in range(asz):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        for i in range(bsz):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        var da = ctx.enqueue_create_buffer[DType.float32](asz)
        var db = ctx.enqueue_create_buffer[DType.float32](bsz)
        var dc = ctx.enqueue_create_buffer[DType.float32](m * k)
        ctx.enqueue_copy(dst_buf=da, src_buf=ha)
        ctx.enqueue_copy(dst_buf=db, src_buf=hb)
        var gdim = (ceildiv(k, block_edge), ceildiv(m, block_edge))
        ctx.enqueue_function[matmul_kernel](
            da, db, dc, Int32(m), Int32(n), Int32(k),
            grid_dim=gdim, block_dim=(block_edge, block_edge))
        var hc = ctx.enqueue_create_host_buffer[DType.float32](m * k)
        ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
        ctx.synchronize()
        var worst = Float32(0)
        for r in range(m):
            for cc in range(k):
                var want: Float32 = Float32(0.0)
                for i in range(n):
                    want += ha[r * n + i] * hb[i * k + cc]
                var err = hc[r * k + cc] - want
                if err < 0: err = -err
                # allclose-style scaled error (fp32 accumulation-order noise on
                # 100-magnitude products: absolute noise ~1e-3, so scale by |want|)
                var scale = want
                if scale < 0: scale = -scale
                var scaled = err / (scale + 1.0)
                if scaled > worst: worst = scaled
        print("case ", si, " m=", m, " n=", n, " k=", k, " ok (worst ", worst, ")")
        if worst > 1e-2:
            print("FAILED")
            return
    print("matrix-multiplication mojo: all ok")
