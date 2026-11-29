# FP16 batched matmul (LeetGPU #57) — Modular Mojo GPU kernel on the GB10.
# C[b] = A[b] @ B[b], fp16 in/out, fp32 accumulate. Mojo 1.2.0, max.gpu
# API. 4x4 register tile (the fp16 gemm kernel) with the batch folded
# into block_idx.y above the m-tiles: batch = bid_y // m_tiles.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime tile = 4
comptime block_edge = 16


def bmm_kernel(a: Pointer[Float16, MutAnyOrigin],
               bmat: Pointer[Float16, MutAnyOrigin],
               c: Pointer[Float16, MutAnyOrigin],
               batch: Int32, m: Int32, n: Int32, k: Int32):
    var m_tiles = ceildiv(Int(m), tile * Int(block_dim.y))
    var bid_y = Int(block_idx.y)
    var b = bid_y // m_tiles
    var mtile = bid_y % m_tiles
    var row0 = (mtile * Int(block_dim.y) + Int(thread_idx.y)) * tile
    var col0 = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * tile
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
        var abase = Int(b) * Int(m) * Int(k)
        var bbase = Int(b) * Int(k) * Int(n)
        while i < k:
            var ii = Int(i)
            var a0 = Float32(a.unsafe_offset(abase + (row0 + 0) * Int(k) + ii)[])
            var a1 = Float32(a.unsafe_offset(abase + (row0 + 1) * Int(k) + ii)[])
            var a2 = Float32(a.unsafe_offset(abase + (row0 + 2) * Int(k) + ii)[])
            var a3 = Float32(a.unsafe_offset(abase + (row0 + 3) * Int(k) + ii)[])
            var b0 = Float32(bmat.unsafe_offset(bbase + ii * Int(n) + col0 + 0)[])
            var b1 = Float32(bmat.unsafe_offset(bbase + ii * Int(n) + col0 + 1)[])
            var b2 = Float32(bmat.unsafe_offset(bbase + ii * Int(n) + col0 + 2)[])
            var b3 = Float32(bmat.unsafe_offset(bbase + ii * Int(n) + col0 + 3)[])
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
        var cbase = Int(b) * Int(m) * Int(n)
        var rk = cbase + row0 * Int(n)
        c.unsafe_offset(rk + col0 + 0)[] = Float16(acc00)
        c.unsafe_offset(rk + col0 + 1)[] = Float16(acc01)
        c.unsafe_offset(rk + col0 + 2)[] = Float16(acc02)
        c.unsafe_offset(rk + col0 + 3)[] = Float16(acc03)
        var rk1 = cbase + (row0 + 1) * Int(n)
        c.unsafe_offset(rk1 + col0 + 0)[] = Float16(acc10)
        c.unsafe_offset(rk1 + col0 + 1)[] = Float16(acc11)
        c.unsafe_offset(rk1 + col0 + 2)[] = Float16(acc12)
        c.unsafe_offset(rk1 + col0 + 3)[] = Float16(acc13)
        var rk2 = cbase + (row0 + 2) * Int(n)
        c.unsafe_offset(rk2 + col0 + 0)[] = Float16(acc20)
        c.unsafe_offset(rk2 + col0 + 1)[] = Float16(acc21)
        c.unsafe_offset(rk2 + col0 + 2)[] = Float16(acc22)
        c.unsafe_offset(rk2 + col0 + 3)[] = Float16(acc23)
        var rk3 = cbase + (row0 + 3) * Int(n)
        c.unsafe_offset(rk3 + col0 + 0)[] = Float16(acc30)
        c.unsafe_offset(rk3 + col0 + 1)[] = Float16(acc31)
        c.unsafe_offset(rk3 + col0 + 2)[] = Float16(acc32)
        c.unsafe_offset(rk3 + col0 + 3)[] = Float16(acc33)
    else:
        var abase = Int(b) * Int(m) * Int(k)
        var bbase = Int(b) * Int(k) * Int(n)
        var cbase = Int(b) * Int(m) * Int(n)
        var row = row0
        while row < Int(m) and row < row0 + tile:
            var col = col0
            while col < Int(n) and col < col0 + tile:
                var acc: Float32 = Float32(0.0)
                var ii: Int32 = 0
                while ii < k:
                    acc += Float32(a.unsafe_offset(abase + row * Int(k) + Int(ii))[]) *
                        Float32(bmat.unsafe_offset(bbase + Int(ii) * Int(n) + col)[])
                    ii += 1
                c.unsafe_offset(cbase + row * Int(n) + col)[] = Float16(acc)
                col += 1
            row += 1


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example BATCH=2, M=2, K=3, N=2
    comptime batch0 = 2
    comptime m0 = 2
    comptime n0 = 2
    comptime k0 = 3
    var ha = ctx.enqueue_create_host_buffer[DType.float16](batch0 * m0 * k0)
    var hb = ctx.enqueue_create_host_buffer[DType.float16](batch0 * k0 * n0)
    ctx.synchronize()
    # A[0] = [[1,2,3],[4,5,6]], A[1] = [[7,8,9],[10,11,12]]
    ha[0] = Float16(1.0)
    ha[1] = Float16(2.0)
    ha[2] = Float16(3.0)
    ha[3] = Float16(4.0)
    ha[4] = Float16(5.0)
    ha[5] = Float16(6.0)
    ha[6] = Float16(7.0)
    ha[7] = Float16(8.0)
    ha[8] = Float16(9.0)
    ha[9] = Float16(10.0)
    ha[10] = Float16(11.0)
    ha[11] = Float16(12.0)
    # B[0] = [[1,2],[3,4],[5,6]], B[1] = [[6,5],[4,3],[2,1]]
    hb[0] = Float16(1.0)
    hb[1] = Float16(2.0)
    hb[2] = Float16(3.0)
    hb[3] = Float16(4.0)
    hb[4] = Float16(5.0)
    hb[5] = Float16(6.0)
    hb[6] = Float16(6.0)
    hb[7] = Float16(5.0)
    hb[8] = Float16(4.0)
    hb[9] = Float16(3.0)
    hb[10] = Float16(2.0)
    hb[11] = Float16(1.0)
    var da = ctx.enqueue_create_buffer[DType.float16](batch0 * m0 * k0)
    var db = ctx.enqueue_create_buffer[DType.float16](batch0 * k0 * n0)
    var dc = ctx.enqueue_create_buffer[DType.float16](batch0 * m0 * n0)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    var m_tiles = ceildiv(m0, tile * block_edge)
    ctx.enqueue_function[bmm_kernel](da, db, dc, Int32(batch0), Int32(m0), Int32(n0), Int32(k0),
        grid_dim=(ceildiv(n0, block_edge), batch0 * m_tiles),
        block_dim=(block_edge, block_edge))
    var hd = ctx.enqueue_create_host_buffer[DType.float16](batch0 * m0 * n0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dc)
    ctx.synchronize()
    # want[0] = [[22,28],[49,64]]; want[1] = [[92,68],[128,95]]
    # (torch-verified: A[1]@B[1] = [[7*6+8*4+9*2, 7*5+8*3+9*1], ...])
    comptime want0 = (22.0, 28.0, 49.0, 64.0, 92.0, 68.0, 128.0, 95.0)
    var bad = 0
    comptime for i in range(batch0 * m0 * n0):
        comptime w = want0[i]
        if abs(Float32(hd[i]) - Float32(w)) > Float32(0.01):
            bad += 1
    print("case 0 mismatches ", bad, " got ", hd[0], hd[1], hd[2], hd[3],
          hd[4], hd[5], hd[6], hd[7])
    if bad > 0:
        print("FAILED")
        return
    # Case 1: random batch=3, 63x65x33 (odd), vs host fp64
    var batch = 3
    var m = 63
    var n = 65
    var k = 33
    var asz = batch * m * k
    var bsz = batch * k * n
    var ha1 = ctx.enqueue_create_host_buffer[DType.float16](asz)
    var hb1 = ctx.enqueue_create_host_buffer[DType.float16](bsz)
    ctx.synchronize()
    var rng_state: UInt64 = 0x354135413
    for i in range(asz):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha1[i] = Float16(Float32((rng_state >> 33) % 2000) / 200.0 - 5.0)
    for i in range(bsz):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb1[i] = Float16(Float32((rng_state >> 33) % 2000) / 200.0 - 5.0)
    var da1 = ctx.enqueue_create_buffer[DType.float16](asz)
    var db1 = ctx.enqueue_create_buffer[DType.float16](bsz)
    var dc1 = ctx.enqueue_create_buffer[DType.float16](batch * m * n)
    ctx.enqueue_copy(dst_buf=da1, src_buf=ha1)
    ctx.enqueue_copy(dst_buf=db1, src_buf=hb1)
    var mt1 = ceildiv(m, tile * block_edge)
    ctx.enqueue_function[bmm_kernel](da1, db1, dc1, Int32(batch), Int32(m), Int32(n), Int32(k),
        grid_dim=(ceildiv(n, block_edge), batch * mt1),
        block_dim=(block_edge, block_edge))
    var hd1 = ctx.enqueue_create_host_buffer[DType.float16](batch * m * n)
    ctx.enqueue_copy(dst_buf=hd1, src_buf=dc1)
    ctx.synchronize()
    bad = 0
    for bb in range(batch):
        for r in range(m):
            for col in range(n):
                var want: Float64 = 0.0
                for i in range(k):
                    want += Float64(ha1[bb * m * k + r * k + i]) *
                        Float64(hb1[bb * k * n + i * n + col])
                var err = abs(Float32(hd1[bb * m * n + r * n + col]) - Float32(want))
                var scale = Float32(abs(want))
                if err > Float32(0.05) * (scale + 1.0):
                    bad += 1
    print("case 1 batch=", batch, " mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    print("fp16-batched-matmul mojo: all ok")
