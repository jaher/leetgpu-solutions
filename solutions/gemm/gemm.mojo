# GEMM (LeetGPU #22) — Modular Mojo GPU kernel on the GB10.
# C = alpha*(A@B) + beta*C_in, fp16 in/out with fp32 accumulate.
# Mojo 1.2.0, max.gpu API. 4x4 register tile with fp32 accumulators;
# fp16 loads via DType.float16 device buffers, converted per element.
# (Mojo 1.2 pointer kernels: Float16 pointers + explicit Float32 casts.)
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime tile = 4
comptime block_edge = 16


def gemm_kernel(a: Pointer[Float16, MutAnyOrigin],
                b: Pointer[Float16, MutAnyOrigin],
                c: Pointer[Float16, MutAnyOrigin],
                m: Int32, n: Int32, k: Int32,
                alpha: Float32, beta: Float32):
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
    var i: Int32 = 0
    var full = (row0 + 3 < Int(m)) and (col0 + 3 < Int(n))
    if full:
        while i < k:
            var ii = Int(i)
            var a0 = Float32(a.unsafe_offset((row0 + 0) * Int(k) + ii)[])
            var a1 = Float32(a.unsafe_offset((row0 + 1) * Int(k) + ii)[])
            var a2 = Float32(a.unsafe_offset((row0 + 2) * Int(k) + ii)[])
            var a3 = Float32(a.unsafe_offset((row0 + 3) * Int(k) + ii)[])
            var b0 = Float32(b.unsafe_offset(ii * Int(n) + col0 + 0)[])
            var b1 = Float32(b.unsafe_offset(ii * Int(n) + col0 + 1)[])
            var b2 = Float32(b.unsafe_offset(ii * Int(n) + col0 + 2)[])
            var b3 = Float32(b.unsafe_offset(ii * Int(n) + col0 + 3)[])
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
        var rk = row0 * Int(n)
        c.unsafe_offset(rk + col0 + 0)[] = Float16(alpha * acc00 + beta * Float32(c.unsafe_offset(rk + col0 + 0)[]))
        c.unsafe_offset(rk + col0 + 1)[] = Float16(alpha * acc01 + beta * Float32(c.unsafe_offset(rk + col0 + 1)[]))
        c.unsafe_offset(rk + col0 + 2)[] = Float16(alpha * acc02 + beta * Float32(c.unsafe_offset(rk + col0 + 2)[]))
        c.unsafe_offset(rk + col0 + 3)[] = Float16(alpha * acc03 + beta * Float32(c.unsafe_offset(rk + col0 + 3)[]))
        var rk1 = (row0 + 1) * Int(n)
        c.unsafe_offset(rk1 + col0 + 0)[] = Float16(alpha * acc10 + beta * Float32(c.unsafe_offset(rk1 + col0 + 0)[]))
        c.unsafe_offset(rk1 + col0 + 1)[] = Float16(alpha * acc11 + beta * Float32(c.unsafe_offset(rk1 + col0 + 1)[]))
        c.unsafe_offset(rk1 + col0 + 2)[] = Float16(alpha * acc12 + beta * Float32(c.unsafe_offset(rk1 + col0 + 2)[]))
        c.unsafe_offset(rk1 + col0 + 3)[] = Float16(alpha * acc13 + beta * Float32(c.unsafe_offset(rk1 + col0 + 3)[]))
        var rk2 = (row0 + 2) * Int(n)
        c.unsafe_offset(rk2 + col0 + 0)[] = Float16(alpha * acc20 + beta * Float32(c.unsafe_offset(rk2 + col0 + 0)[]))
        c.unsafe_offset(rk2 + col0 + 1)[] = Float16(alpha * acc21 + beta * Float32(c.unsafe_offset(rk2 + col0 + 1)[]))
        c.unsafe_offset(rk2 + col0 + 2)[] = Float16(alpha * acc22 + beta * Float32(c.unsafe_offset(rk2 + col0 + 2)[]))
        c.unsafe_offset(rk2 + col0 + 3)[] = Float16(alpha * acc23 + beta * Float32(c.unsafe_offset(rk2 + col0 + 3)[]))
        var rk3 = (row0 + 3) * Int(n)
        c.unsafe_offset(rk3 + col0 + 0)[] = Float16(alpha * acc30 + beta * Float32(c.unsafe_offset(rk3 + col0 + 0)[]))
        c.unsafe_offset(rk3 + col0 + 1)[] = Float16(alpha * acc31 + beta * Float32(c.unsafe_offset(rk3 + col0 + 1)[]))
        c.unsafe_offset(rk3 + col0 + 2)[] = Float16(alpha * acc32 + beta * Float32(c.unsafe_offset(rk3 + col0 + 2)[]))
        c.unsafe_offset(rk3 + col0 + 3)[] = Float16(alpha * acc33 + beta * Float32(c.unsafe_offset(rk3 + col0 + 3)[]))
    else:
        var row = row0
        while row < Int(m) and row < row0 + tile:
            var col = col0
            while col < Int(n) and col < col0 + tile:
                var acc: Float32 = Float32(0.0)
                var ii: Int32 = 0
                while ii < k:
                    acc += Float32(a.unsafe_offset(row * Int(k) + Int(ii))[]) *
                        Float32(b.unsafe_offset(Int(ii) * Int(n) + col)[])
                    ii += 1
                c.unsafe_offset(row * Int(n) + col)[] = Float16(
                    alpha * acc + beta * Float32(c.unsafe_offset(row * Int(n) + col)[]))
                col += 1
            row += 1


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement-like 2x2x2 with alpha=1, beta=1
    # A=[[1,2],[3,4]], B=[[5,6],[7,8]], C=[[1,1],[1,1]]
    # A@B = [[19,22],[43,50]]; C_out = 1*(A@B) + 1*C = [[20,23],[44,51]]
    comptime m0 = 2
    comptime n0 = 2
    comptime k0 = 2
    var ha = ctx.enqueue_create_host_buffer[DType.float16](4)
    var hb = ctx.enqueue_create_host_buffer[DType.float16](4)
    var hc = ctx.enqueue_create_host_buffer[DType.float16](4)
    ctx.synchronize()
    ha[0] = Float16(1.0)
    ha[1] = Float16(2.0)
    ha[2] = Float16(3.0)
    ha[3] = Float16(4.0)
    hb[0] = Float16(5.0)
    hb[1] = Float16(6.0)
    hb[2] = Float16(7.0)
    hb[3] = Float16(8.0)
    hc[0] = Float16(1.0)
    hc[1] = Float16(1.0)
    hc[2] = Float16(1.0)
    hc[3] = Float16(1.0)
    var da = ctx.enqueue_create_buffer[DType.float16](4)
    var db = ctx.enqueue_create_buffer[DType.float16](4)
    var dc = ctx.enqueue_create_buffer[DType.float16](4)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_copy(dst_buf=dc, src_buf=hc)
    ctx.enqueue_function[gemm_kernel](da, db, dc, Int32(m0), Int32(n0), Int32(k0),
        Float32(1.0), Float32(1.0),
        grid_dim=(ceildiv(n0, block_edge), ceildiv(m0, block_edge)),
        block_dim=(block_edge, block_edge))
    var hd = ctx.enqueue_create_host_buffer[DType.float16](4)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dc)
    ctx.synchronize()
    comptime want0 = (20.0, 23.0, 44.0, 51.0)
    var bad = 0
    comptime for i in range(4):
        comptime w = want0[i]
        if abs(Float32(hd[i]) - Float32(w)) > Float32(0.01):
            bad += 1
    print("case 0 mismatches ", bad, " got ", hd[0], hd[1], hd[2], hd[3])
    if bad > 0:
        print("FAILED")
        return
    # Case 1: random 256x192x128 (odd-ish), alpha=1 beta=1, vs host fp64
    var m = 256
    var n = 192
    var k = 128
    var asz = m * k
    var bsz = k * n
    var ha1 = ctx.enqueue_create_host_buffer[DType.float16](asz)
    var hb1 = ctx.enqueue_create_host_buffer[DType.float16](bsz)
    var hc1 = ctx.enqueue_create_host_buffer[DType.float16](m * n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x254125412
    for i in range(asz):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha1[i] = Float16(Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0)
    for i in range(bsz):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb1[i] = Float16(Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0)
    for i in range(m * n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hc1[i] = Float16(Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0)
    var da1 = ctx.enqueue_create_buffer[DType.float16](asz)
    var db1 = ctx.enqueue_create_buffer[DType.float16](bsz)
    var dc1 = ctx.enqueue_create_buffer[DType.float16](m * n)
    ctx.enqueue_copy(dst_buf=da1, src_buf=ha1)
    ctx.enqueue_copy(dst_buf=db1, src_buf=hb1)
    ctx.enqueue_copy(dst_buf=dc1, src_buf=hc1)
    ctx.enqueue_function[gemm_kernel](da1, db1, dc1, Int32(m), Int32(n), Int32(k),
        Float32(1.0), Float32(1.0),
        grid_dim=(ceildiv(n, block_edge), ceildiv(m, block_edge)),
        block_dim=(block_edge, block_edge))
    var hd1 = ctx.enqueue_create_host_buffer[DType.float16](m * n)
    ctx.enqueue_copy(dst_buf=hd1, src_buf=dc1)
    ctx.synchronize()
    bad = 0
    for r in range(m):
        for col in range(n):
            var want: Float64 = 0.0
            for i in range(k):
                want += Float64(ha1[r * k + i]) * Float64(hb1[i * n + col])
            want += Float64(hc1[r * n + col])
            var err = abs(Float32(hd1[r * n + col]) - Float32(want))
            # fp16 inputs round to 10-bit mantissas: vs the fp64 reference of
            # the ROUNDED inputs, the fp32-accumulated result is ~1e-3 — and
            # the fp16 output rounding adds up to 5e-3 relative. Gate 0.05
            # (the upstream tolerance) scaled by |want|.
            var scale = Float32(abs(want))
            if err > Float32(0.05) * (scale + 1.0):
                bad += 1
    print("case 1 m=", m, " mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    print("gemm mojo: all ok")
