# INT8 quantized matmul (LeetGPU #32) — Modular Mojo GPU kernel on the GB10.
# C = clamp(rint((A-zA)(B-zB)·sA·sB/sC)+zC, -128, 127); rint = round-half-
# to-even; product sum int32-exact. Mojo 1.2.0, max.gpu API (no int8 dot,
# no atomics needed): scalar IMAD over Int8 products widened to Int32 —
# sum a*b is int32-exact (|S| <= 128*127*2048 < 2^31 at the max K), and the
# zero-point correction is applied algebraically in the epilogue:
#   sum (a-zA)(b-zB) = S - zB*sa[i] - zA*sb[j] + K*zA*zB
# with sa/sb the int32 row/col sums from two pre-pass kernels (the CUDA
# winner's scheme, keeping the MAC loop on raw int8). round-half-to-even
# is implemented manually (floor + exact-.5 ties-to-even fixup).
from std.math import ceildiv, floor
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def rint_half_even(x: Float32) -> Float32:
    var fl = floor(x)
    var frac = x - fl
    if frac > 0.5:
        return fl + 1.0
    if frac < 0.5:
        return fl
    # exact .5: round to even
    var two = fl * 0.5
    if two == floor(two):
        return fl
    return fl + 1.0


def rowsum_kernel(a: Pointer[Int8, MutAnyOrigin],
                  sa: Pointer[Int32, MutAnyOrigin], k: Int32):
    # one thread per row (launched block_dim=1): serial K loop
    var row = Int(block_idx.x)
    var acc: Int32 = 0
    for i in range(Int(k)):
        acc += Int32(a.unsafe_offset(row * Int(k) + i)[])
    sa.unsafe_offset(row)[] = acc


def colsum_kernel(b: Pointer[Int8, MutAnyOrigin],
                  sb: Pointer[Int32, MutAnyOrigin],
                  n: Int32, k: Int32):
    # one thread per col (launched block_dim=1): serial K loop
    var col = Int(block_idx.x)
    var acc: Int32 = 0
    for i in range(Int(k)):
        acc += Int32(b.unsafe_offset(i * Int(n) + col)[])
    sb.unsafe_offset(col)[] = acc


def qmm_kernel(a: Pointer[Int8, MutAnyOrigin],
               b: Pointer[Int8, MutAnyOrigin],
               c: Pointer[Int8, MutAnyOrigin],
               sa: Pointer[Int32, MutAnyOrigin],
               sb: Pointer[Int32, MutAnyOrigin],
               m: Int32, n: Int32, k: Int32,
               z_a: Int32, z_b: Int32, z_c: Int32, scale: Float32):
    var col = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var row = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    if row < Int(m) and col < Int(n):
        var acc: Int32 = 0
        for i in range(Int(k)):
            var av = Int32(a.unsafe_offset(row * Int(k) + i)[])
            var bv = Int32(b.unsafe_offset(i * Int(n) + col)[])
            acc += av * bv
        var corr = acc - z_b * sa[row] - z_a * sb[col] + z_a * z_b * Int32(k)
        var scaled = Float32(corr) * scale
        var rr = rint_half_even(scaled) + Float32(z_c)
        if rr > 127.0:
            rr = 127.0
        if rr < -128.0:
            rr = -128.0
        c.unsafe_offset(row * Int(n) + col)[] = Int8(rr)


def run_case[m: Int, n: Int, k: Int](ctx: DeviceContext, seed: UInt64,
        s_a: Float32, s_b: Float32, s_c: Float32,
        z_a: Int, z_b: Int, z_c: Int) raises -> Bool:
    comptime na = m * k
    comptime nb = k * n
    comptime nc = m * n
    var ha = ctx.enqueue_create_host_buffer[DType.int8](na)
    var hb = ctx.enqueue_create_host_buffer[DType.int8](nb)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(na):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Int8((rng_state >> 33) % 256) - 128
    for i in range(nb):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Int8((rng_state >> 33) % 256) - 128
    var da = ctx.enqueue_create_buffer[DType.int8](na)
    var db = ctx.enqueue_create_buffer[DType.int8](nb)
    var dc = ctx.enqueue_create_buffer[DType.int8](nc)
    var dsa = ctx.enqueue_create_buffer[DType.int32](m)
    var dsb = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_function[rowsum_kernel](da, dsa, Int32(k),
        grid_dim=m, block_dim=1)
    ctx.enqueue_function[colsum_kernel](db, dsb, Int32(n), Int32(k),
        grid_dim=n, block_dim=1)
    ctx.enqueue_function[qmm_kernel](da, db, dc, dsa, dsb,
        Int32(m), Int32(n), Int32(k), Int32(z_a), Int32(z_b), Int32(z_c),
        s_a * s_b / s_c,
        grid_dim=(ceildiv(n, 16), ceildiv(m, 16)), block_dim=(16, 16))
    var hc = ctx.enqueue_create_host_buffer[DType.int8](nc)
    ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
    ctx.synchronize()
    # host reference: int64-exact corr, fp32 scale, half-to-even, clamp
    var bad = 0
    for r in range(m):
        for col in range(n):
            var s: Int64 = 0
            for i in range(k):
                s += Int64(ha[r * k + i]) * Int64(hb[i * n + col])
            # compute sa[r], sb[col] on host
            var sarow: Int64 = 0
            for i in range(k):
                sarow += Int64(ha[r * k + i])
            var sbcol: Int64 = 0
            for i in range(k):
                sbcol += Int64(hb[i * n + col])
            var corr64 = s - Int64(z_b) * sarow - Int64(z_a) * sbcol \
                + Int64(z_a * z_b * k)
            var scaled = Float32(corr64) * (s_a * s_b / s_c)
            var rr = rint_half_even(scaled) + Float32(z_c)
            if rr > 127.0:
                rr = 127.0
            if rr < -128.0:
                rr = -128.0
            var want = Int(rr)
            var got = Int(hc[r * n + col])
            if got < want - 1 or got > want + 1:
                bad += 1
    print("case ", m, "x", n, "x", k, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # statement example 1: A=[[1,2],[3,4]], B=[[5,6],[7,8]], want [[8,9],[17,20]]
    comptime e_na = 4
    comptime e_nb = 4
    var ha = ctx.enqueue_create_host_buffer[DType.int8](e_na)
    var hb = ctx.enqueue_create_host_buffer[DType.int8](e_nb)
    var hc = ctx.enqueue_create_host_buffer[DType.int8](e_na)
    ctx.synchronize()
    ha[0] = 1
    ha[1] = 2
    ha[2] = 3
    ha[3] = 4
    hb[0] = 5
    hb[1] = 6
    hb[2] = 7
    hb[3] = 8
    var da = ctx.enqueue_create_buffer[DType.int8](e_na)
    var db = ctx.enqueue_create_buffer[DType.int8](e_nb)
    var dc = ctx.enqueue_create_buffer[DType.int8](e_na)
    var dsa = ctx.enqueue_create_buffer[DType.int32](2)
    var dsb = ctx.enqueue_create_buffer[DType.int32](2)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_function[rowsum_kernel](da, dsa, Int32(2),
        grid_dim=2, block_dim=1)
    ctx.enqueue_function[colsum_kernel](db, dsb, Int32(2), Int32(2),
        grid_dim=2, block_dim=1)
    ctx.enqueue_function[qmm_kernel](da, db, dc, dsa, dsb,
        Int32(2), Int32(2), Int32(2), Int32(0), Int32(0), Int32(0),
        Float32(0.1) * Float32(0.2) / Float32(0.05),
        grid_dim=(1, 1), block_dim=(16, 16))
    ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
    ctx.synchronize()
    # want: corr=[[19,22],[43,50]]; scaled=corr*0.4=[7.6,8.8,17.2,20] -> [8,9,17,20]
    var ok = hc[0] == 8 and hc[1] == 9 and hc[2] == 17 and hc[3] == 20
    print("example1:", hc[0], hc[1], hc[2], hc[3], "ok" if ok else "FAIL")
    if not ok:
        print("FAILED")
        return
    # example 2: A=[1,2], B=[[3],[4]], sA=sB=sC=1, zA=1,zB=3,zC=5 -> want 6
    var ha2 = ctx.enqueue_create_host_buffer[DType.int8](2)
    var hb2 = ctx.enqueue_create_host_buffer[DType.int8](2)
    var hc2 = ctx.enqueue_create_host_buffer[DType.int8](1)
    ctx.synchronize()
    ha2[0] = 1
    ha2[1] = 2
    hb2[0] = 3
    hb2[1] = 4
    var da2 = ctx.enqueue_create_buffer[DType.int8](2)
    var db2 = ctx.enqueue_create_buffer[DType.int8](2)
    var dc2 = ctx.enqueue_create_buffer[DType.int8](1)
    var dsa2 = ctx.enqueue_create_buffer[DType.int32](1)
    var dsb2 = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=da2, src_buf=ha2)
    ctx.enqueue_copy(dst_buf=db2, src_buf=hb2)
    ctx.enqueue_function[rowsum_kernel](da2, dsa2, Int32(2),
        grid_dim=1, block_dim=1)
    ctx.enqueue_function[colsum_kernel](db2, dsb2, Int32(1), Int32(2),
        grid_dim=1, block_dim=1)
    ctx.enqueue_function[qmm_kernel](da2, db2, dc2, dsa2, dsb2,
        Int32(1), Int32(1), Int32(2), Int32(1), Int32(3), Int32(5),
        Float32(1.0),
        grid_dim=(1, 1), block_dim=(16, 16))
    ctx.enqueue_copy(dst_buf=hc2, src_buf=dc2)
    ctx.synchronize()
    # corr = (1-1)(3-3) + (2-1)(4-3) = 1; scaled=1; rint=1; +5 = 6
    ok = hc2[0] == 6
    print("example2:", hc2[0], "ok" if ok else "FAIL")
    if not ok:
        print("FAILED")
        return
    # half-to-even: A=[1,0], B=[[5],[0]], sC=2 -> 5/2=2.5 -> 2
    var ha3 = ctx.enqueue_create_host_buffer[DType.int8](2)
    var hb3 = ctx.enqueue_create_host_buffer[DType.int8](2)
    var hc3 = ctx.enqueue_create_host_buffer[DType.int8](1)
    ctx.synchronize()
    ha3[0] = 1
    ha3[1] = 0
    hb3[0] = 5
    hb3[1] = 0
    var da3 = ctx.enqueue_create_buffer[DType.int8](2)
    var db3 = ctx.enqueue_create_buffer[DType.int8](2)
    var dc3 = ctx.enqueue_create_buffer[DType.int8](1)
    var dsa3 = ctx.enqueue_create_buffer[DType.int32](1)
    var dsb3 = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=da3, src_buf=ha3)
    ctx.enqueue_copy(dst_buf=db3, src_buf=hb3)
    ctx.enqueue_function[rowsum_kernel](da3, dsa3, Int32(2),
        grid_dim=1, block_dim=1)
    ctx.enqueue_function[colsum_kernel](db3, dsb3, Int32(1), Int32(2),
        grid_dim=1, block_dim=1)
    ctx.enqueue_function[qmm_kernel](da3, db3, dc3, dsa3, dsb3,
        Int32(1), Int32(1), Int32(2), Int32(0), Int32(0), Int32(0),
        Float32(1.0) * Float32(1.0) / Float32(2.0),
        grid_dim=(1, 1), block_dim=(16, 16))
    ctx.enqueue_copy(dst_buf=hc3, src_buf=dc3)
    ctx.synchronize()
    ok = hc3[0] == 2
    print("half-to-even:", hc3[0], "ok" if ok else "FAIL")
    if not ok:
        print("FAILED")
        return
    # random cases with zero-points
    if not run_case[17, 13, 31](ctx, 0x3333333, 0.02, 0.03, 0.05, -7, 11, 3):
        print("FAILED")
        return
    if not run_case[64, 96, 128](ctx, 0x4444444, 0.01, 0.02, 0.03, 5, -9, -2):
        print("FAILED")
        return
    print("int8-quantized-matmul mojo: all ok")
