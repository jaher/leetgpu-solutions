# Token embedding layer (LeetGPU #106) — Modular Mojo GPU kernels on the
# GB10. out[b,t,:] = LayerNorm(tok_emb[tid] + pos_emb[pid]) with gamma/
# beta affine. Mojo 1.2.0, max.gpu API.
# Per (b,t) row (one block of 256 lanes): kernel 1 gathers and accumulates
# per-lane sum/sumsq into slots; host folds mean/var per row into device
# buffers; kernel 2 re-gathers, normalizes (reading THIS row's mean/inv
# from the buffers — the min-p-sampling lesson: per-row parameters must
# be device buffers, not scalar args), applies the affine.
from std.math import ceildiv, rsqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def stats_kernel(tid: Pointer[UInt32, MutAnyOrigin],
                 pid: Pointer[UInt32, MutAnyOrigin],
                 te: Pointer[Float32, MutAnyOrigin],
                 pe: Pointer[Float32, MutAnyOrigin],
                 ssum: Pointer[Float32, MutAnyOrigin],
                 ssq: Pointer[Float32, MutAnyOrigin],
                 t: Int32, d: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var b = row // Int(t)
    var tt = row % Int(t)
    var tok = tid.unsafe_offset(b * Int(t) + tt)[]
    var pos = pid.unsafe_offset(tt)[]
    var acc_s: Float32 = Float32(0.0)
    var acc_q: Float32 = Float32(0.0)
    var i = lane
    while i < Int(d):
        var val = te.unsafe_offset(Int(tok) * Int(d) + i)[] + pe.unsafe_offset(Int(pos) * Int(d) + i)[]
        acc_s += val
        acc_q += val * val
        i += block_size
    ssum.unsafe_offset(row * block_size + lane)[] = acc_s
    ssq.unsafe_offset(row * block_size + lane)[] = acc_q


def norm_kernel(tid: Pointer[UInt32, MutAnyOrigin],
                pid: Pointer[UInt32, MutAnyOrigin],
                te: Pointer[Float32, MutAnyOrigin],
                pe: Pointer[Float32, MutAnyOrigin],
                g: Pointer[Float32, MutAnyOrigin],
                bt: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                meanbuf: Pointer[Float32, MutAnyOrigin],
                invbuf: Pointer[Float32, MutAnyOrigin],
                t: Int32, d: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var b = row // Int(t)
    var tt = row % Int(t)
    var tok = tid.unsafe_offset(b * Int(t) + tt)[]
    var pos = pid.unsafe_offset(tt)[]
    var mean = meanbuf.unsafe_offset(row)[]
    var inv = invbuf.unsafe_offset(row)[]
    var i = lane
    while i < Int(d):
        var val = te.unsafe_offset(Int(tok) * Int(d) + i)[] + pe.unsafe_offset(Int(pos) * Int(d) + i)[]
        var normed = (val - mean) * inv
        dst.unsafe_offset(row * Int(d) + i)[] = normed * g.unsafe_offset(i)[] + bt.unsafe_offset(i)[]
        i += block_size


def main() raises:
    var ctx = DeviceContext()
    # Case 0: B=2, T=2, V=4, P=2, D=4 — fixed payload vs host reference
    comptime b0 = 2
    comptime t0 = 2
    comptime v0 = 4
    comptime p0 = 2
    comptime d0 = 4
    var ht = ctx.enqueue_create_host_buffer[DType.uint32](b0 * t0)
    var hp = ctx.enqueue_create_host_buffer[DType.uint32](t0)
    var hte = ctx.enqueue_create_host_buffer[DType.float32](v0 * d0)
    var hpe = ctx.enqueue_create_host_buffer[DType.float32](p0 * d0)
    var hg = ctx.enqueue_create_host_buffer[DType.float32](d0)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](d0)
    ctx.synchronize()
    ht[0] = UInt32(0)
    ht[1] = UInt32(1)
    ht[2] = UInt32(2)
    ht[3] = UInt32(3)
    hp[0] = UInt32(0)
    hp[1] = UInt32(1)
    for i in range(v0 * d0):
        hte[i] = Float32(i % 7) * Float32(0.25) - Float32(0.75)
    for i in range(p0 * d0):
        hpe[i] = Float32(i % 5) * Float32(0.2) - Float32(0.4)
    for i in range(d0):
        hg[i] = Float32(1.0) + Float32(i) * Float32(0.1)
        hb[i] = Float32(i) * Float32(0.05) - Float32(0.05)

    var nb0 = b0 * t0
    var dt = ctx.enqueue_create_buffer[DType.uint32](b0 * t0)
    var dpp = ctx.enqueue_create_buffer[DType.uint32](t0)
    var dte = ctx.enqueue_create_buffer[DType.float32](v0 * d0)
    var dppe = ctx.enqueue_create_buffer[DType.float32](p0 * d0)
    var dg = ctx.enqueue_create_buffer[DType.float32](d0)
    var dbb = ctx.enqueue_create_buffer[DType.float32](d0)
    var dout = ctx.enqueue_create_buffer[DType.float32](nb0 * d0)
    var dss = ctx.enqueue_create_buffer[DType.float32](nb0 * block_size)
    var dsq = ctx.enqueue_create_buffer[DType.float32](nb0 * block_size)
    ctx.enqueue_copy(dst_buf=dt, src_buf=ht)
    ctx.enqueue_copy(dst_buf=dpp, src_buf=hp)
    ctx.enqueue_copy(dst_buf=dte, src_buf=hte)
    ctx.enqueue_copy(dst_buf=dppe, src_buf=hpe)
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=dbb, src_buf=hb)
    ctx.enqueue_function[stats_kernel](dt, dpp, dte, dppe, dss, dsq,
        Int32(t0), Int32(d0), grid_dim=nb0, block_dim=block_size)
    var hss = ctx.enqueue_create_host_buffer[DType.float32](nb0 * block_size)
    var hsq = ctx.enqueue_create_host_buffer[DType.float32](nb0 * block_size)
    ctx.enqueue_copy(dst_buf=hss, src_buf=dss)
    ctx.enqueue_copy(dst_buf=hsq, src_buf=dsq)
    ctx.synchronize()
    var means = ctx.enqueue_create_host_buffer[DType.float32](nb0)
    var invs = ctx.enqueue_create_host_buffer[DType.float32](nb0)
    ctx.synchronize()
    for row in range(nb0):
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for l in range(block_size):
            s += Float64(hss[row * block_size + l])
            q += Float64(hsq[row * block_size + l])
        var mean = s / Float64(d0)
        var varr = q / Float64(d0) - mean * mean
        means[row] = Float32(mean)
        invs[row] = Float32(rsqrt(varr + 1e-5))
    var dmean = ctx.enqueue_create_buffer[DType.float32](nb0)
    var dinv = ctx.enqueue_create_buffer[DType.float32](nb0)
    ctx.enqueue_copy(dst_buf=dmean, src_buf=means)
    ctx.enqueue_copy(dst_buf=dinv, src_buf=invs)
    ctx.enqueue_function[norm_kernel](dt, dpp, dte, dppe, dg, dbb, dout,
        dmean, dinv, Int32(t0), Int32(d0), grid_dim=nb0, block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](nb0 * d0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dout)
    ctx.synchronize()
    var worst = Float32(0)
    for row in range(nb0):
        var b = row // t0
        var tt = row % t0
        var tok = Int(ht[b * t0 + tt])
        var pos = Int(hp[tt])
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for i in range(d0):
            var val = Float64(hte[tok * d0 + i]) + Float64(hpe[pos * d0 + i])
            s += val
            q += val * val
        var mean = s / Float64(d0)
        var varr = q / Float64(d0) - mean * mean
        var inv = rsqrt(varr + 1e-5)
        for i in range(d0):
            var val = Float64(hte[tok * d0 + i]) + Float64(hpe[pos * d0 + i])
            var want = Float32((val - mean) * inv * Float64(hg[i]) + Float64(hb[i]))
            var err = hd[row * d0 + i] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 0 ok (worst ", worst, ")")
    if worst > 1e-5:
        print("FAILED")
        return

    # Case 1: random B=3, T=17, V=100, P=33, D=48 (odd shapes)
    var b = 3
    var t = 17
    var v = 100
    var p = 33
    var d = 48
    var ht1 = ctx.enqueue_create_host_buffer[DType.uint32](b * t)
    var hp1 = ctx.enqueue_create_host_buffer[DType.uint32](t)
    var hte1 = ctx.enqueue_create_host_buffer[DType.float32](v * d)
    var hpe1 = ctx.enqueue_create_host_buffer[DType.float32](p * d)
    var hg1 = ctx.enqueue_create_host_buffer[DType.float32](d)
    var hb1 = ctx.enqueue_create_host_buffer[DType.float32](d)
    ctx.synchronize()
    var rng_state: UInt64 = 0x954195419
    for i in range(b * t):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ht1[i] = UInt32((rng_state >> 33) % UInt64(v))
    for i in range(t):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hp1[i] = UInt32((rng_state >> 33) % UInt64(p))
    for i in range(v * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hte1[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(p * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hpe1[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hg1[i] = Float32((rng_state >> 33) % 1000) / 1000.0 + 0.5
        hb1[i] = Float32((rng_state >> 33) % 1000) / 1000.0 - 0.5

    var nb = b * t
    var dt1 = ctx.enqueue_create_buffer[DType.uint32](b * t)
    var dpp1 = ctx.enqueue_create_buffer[DType.uint32](t)
    var dte1 = ctx.enqueue_create_buffer[DType.float32](v * d)
    var dppe1 = ctx.enqueue_create_buffer[DType.float32](p * d)
    var dg1 = ctx.enqueue_create_buffer[DType.float32](d)
    var dbb1 = ctx.enqueue_create_buffer[DType.float32](d)
    var dout1 = ctx.enqueue_create_buffer[DType.float32](nb * d)
    var dss1 = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    var dsq1 = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=dt1, src_buf=ht1)
    ctx.enqueue_copy(dst_buf=dpp1, src_buf=hp1)
    ctx.enqueue_copy(dst_buf=dte1, src_buf=hte1)
    ctx.enqueue_copy(dst_buf=dppe1, src_buf=hpe1)
    ctx.enqueue_copy(dst_buf=dg1, src_buf=hg1)
    ctx.enqueue_copy(dst_buf=dbb1, src_buf=hb1)
    ctx.enqueue_function[stats_kernel](dt1, dpp1, dte1, dppe1, dss1, dsq1,
        Int32(t), Int32(d), grid_dim=nb, block_dim=block_size)
    var hss1 = ctx.enqueue_create_host_buffer[DType.float32](nb * block_size)
    var hsq1 = ctx.enqueue_create_host_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=hss1, src_buf=dss1)
    ctx.enqueue_copy(dst_buf=hsq1, src_buf=dsq1)
    ctx.synchronize()
    var means1 = ctx.enqueue_create_host_buffer[DType.float32](nb)
    var invs1 = ctx.enqueue_create_host_buffer[DType.float32](nb)
    ctx.synchronize()
    for row in range(nb):
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for l in range(block_size):
            s += Float64(hss1[row * block_size + l])
            q += Float64(hsq1[row * block_size + l])
        var mean = s / Float64(d)
        var varr = q / Float64(d) - mean * mean
        means1[row] = Float32(mean)
        invs1[row] = Float32(rsqrt(varr + 1e-5))
    var dmean1 = ctx.enqueue_create_buffer[DType.float32](nb)
    var dinv1 = ctx.enqueue_create_buffer[DType.float32](nb)
    ctx.enqueue_copy(dst_buf=dmean1, src_buf=means1)
    ctx.enqueue_copy(dst_buf=dinv1, src_buf=invs1)
    ctx.enqueue_function[norm_kernel](dt1, dpp1, dte1, dppe1, dg1, dbb1, dout1,
        dmean1, dinv1, Int32(t), Int32(d), grid_dim=nb, block_dim=block_size)
    var hd1 = ctx.enqueue_create_host_buffer[DType.float32](nb * d)
    ctx.enqueue_copy(dst_buf=hd1, src_buf=dout1)
    ctx.synchronize()
    worst = Float32(0)
    for row in range(nb):
        var bb = row // t
        var tt = row % t
        var tok = Int(ht1[bb * t + tt])
        var pos = Int(hp1[tt])
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for i in range(d):
            var val = Float64(hte1[tok * d + i]) + Float64(hpe1[pos * d + i])
            s += val
            q += val * val
        var mean = s / Float64(d)
        var varr = q / Float64(d) - mean * mean
        var inv = rsqrt(varr + 1e-5)
        for i in range(d):
            var val = Float64(hte1[tok * d + i]) + Float64(hpe1[pos * d + i])
            var want = Float32((val - mean) * inv * Float64(hg1[i]) + Float64(hb1[i]))
            var err = hd1[row * d + i] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 1 b=", b, " ok (worst ", worst, ")")
    if worst > 1e-5:
        print("FAILED")
        return
    print("token-embedding-layer mojo: all ok")
