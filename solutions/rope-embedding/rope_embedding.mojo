# Rotary positional embedding (LeetGPU #61) — Modular Mojo GPU kernel on
# the GB10. rotate-half RoPE: out = Q*cos + rot(Q)*sin with
# rot(Q) = [-Q[H:], Q[:H]], H = D/2. Mojo 1.2.0, max.gpu API.
# One thread per (row, half-column) pair: computes BOTH halves' outputs
# from one (x1, x2, c1, c2, s1, s2) load set — 5 streams amortized over
# 2 output halves.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def rope_kernel(q: Pointer[Float32, MutAnyOrigin],
                cos: Pointer[Float32, MutAnyOrigin],
                sin: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                m: Int32, d: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var h = Int(d) // 2
    var total = Int(m) * h
    if tid < total:
        var row = tid // h
        var col = tid % h
        var base = row * Int(d)
        var x1 = q.unsafe_offset(base + col)[]
        var x2 = q.unsafe_offset(base + h + col)[]
        var c1 = cos.unsafe_offset(base + col)[]
        var c2 = cos.unsafe_offset(base + h + col)[]
        var s1 = sin.unsafe_offset(base + col)[]
        var s2 = sin.unsafe_offset(base + h + col)[]
        dst.unsafe_offset(base + col)[] = x1 * c1 - x2 * s1
        dst.unsafe_offset(base + h + col)[] = x2 * c2 + x1 * s2


def main() raises:
    var ctx = DeviceContext()
    # Case 0: Q=[[1,0,2,3]] (D=4, H=2), fixed tables cos=[1,0.5|0.5,1],
    # sin=[0,1|1,0]. x1=[1,0], x2=[2,3], c1=[1,0.5], c2=[0.5,1],
    # s1=[0,1], s2=[1,0]:
    # out[0] = x1[0]*c1[0] - x2[0]*s1[0] = 1*1 - 2*0 = 1
    # out[1] = x1[1]*c1[1] - x2[1]*s1[1] = 0*0.5 - 3*1 = -3
    # out[2] = x2[0]*c2[0] + x1[0]*s2[0] = 2*0.5 + 1*1 = 2
    # out[3] = x2[1]*c2[1] + x1[1]*s2[1] = 3*1 + 0*0 = 3
    comptime m0 = 1
    comptime d0 = 4
    var hq = ctx.enqueue_create_host_buffer[DType.float32](m0 * d0)
    var hc = ctx.enqueue_create_host_buffer[DType.float32](m0 * d0)
    var hs = ctx.enqueue_create_host_buffer[DType.float32](m0 * d0)
    ctx.synchronize()
    hq[0] = Float32(1.0)
    hq[1] = Float32(0.0)
    hq[2] = Float32(2.0)
    hq[3] = Float32(3.0)
    hc[0] = Float32(1.0)
    hc[1] = Float32(0.5)
    hc[2] = Float32(0.5)
    hc[3] = Float32(1.0)
    hs[0] = Float32(0.0)
    hs[1] = Float32(1.0)
    hs[2] = Float32(1.0)
    hs[3] = Float32(0.0)
    var dq = ctx.enqueue_create_buffer[DType.float32](m0 * d0)
    var dc = ctx.enqueue_create_buffer[DType.float32](m0 * d0)
    var dsn = ctx.enqueue_create_buffer[DType.float32](m0 * d0)
    var dd = ctx.enqueue_create_buffer[DType.float32](m0 * d0)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dc, src_buf=hc)
    ctx.enqueue_copy(dst_buf=dsn, src_buf=hs)
    var total = m0 * (d0 // 2)
    ctx.enqueue_function[rope_kernel](dq, dc, dsn, dd, Int32(m0), Int32(d0),
        grid_dim=ceildiv(total, 256), block_dim=256)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](m0 * d0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    comptime want0 = (1.0, -3.0, 2.0, 3.0)
    var bad = 0
    comptime for i in range(m0 * d0):
        comptime w = want0[i]
        if hd[i] != Float32(w):
            bad += 1
    print("case 0 mismatches ", bad, " got ", hd[0], hd[1], hd[2], hd[3])
    if bad > 0:
        print("FAILED")
        return
    # Case 1: random 517 x 128 vs host reference
    var m = 517
    var d = 128
    var h = d // 2
    var qa = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var ca = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var sa = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.synchronize()
    var rng_state: UInt64 = 0xF540F540F
    for i in range(m * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        qa[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ca[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        sa[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var dqa = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dca = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dsa = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dda = ctx.enqueue_create_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=dqa, src_buf=qa)
    ctx.enqueue_copy(dst_buf=dca, src_buf=ca)
    ctx.enqueue_copy(dst_buf=dsa, src_buf=sa)
    var tot = m * h
    ctx.enqueue_function[rope_kernel](dqa, dca, dsa, dda, Int32(m), Int32(d),
        grid_dim=ceildiv(tot, 256), block_dim=256)
    var hda = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=hda, src_buf=dda)
    ctx.synchronize()
    var worst = Float32(0)
    for row in range(m):
        for col in range(h):
            var x1 = Float64(qa[row * d + col])
            var x2 = Float64(qa[row * d + h + col])
            var c1 = Float64(ca[row * d + col])
            var c2 = Float64(ca[row * d + h + col])
            var s1 = Float64(sa[row * d + col])
            var s2 = Float64(sa[row * d + h + col])
            var w0 = x1 * c1 - x2 * s1
            var w1 = x2 * c2 + x1 * s2
            var e0 = hda[row * d + col] - Float32(w0)
            if e0 < 0: e0 = -e0
            var scale0 = Float32(abs(w0))
            var sc0 = e0 / (scale0 + 1.0)
            if sc0 > worst: worst = sc0
            var e1 = hda[row * d + h + col] - Float32(w1)
            if e1 < 0: e1 = -e1
            var scale1 = Float32(abs(w1))
            var sc1 = e1 / (scale1 + 1.0)
            if sc1 > worst: worst = sc1
    print("case 1 m=", m, " ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    print("rope-embedding mojo: all ok")
