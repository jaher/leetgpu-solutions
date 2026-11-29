# Layer normalization (LeetGPU #113) — Modular Mojo GPU kernels on the
# GB10. Rowwise LayerNorm over C (biased var), gamma/beta affine.
# Mojo 1.2.0, max.gpu API.
# Two kernels (the token-embedding structure): stats (per-lane sum/sumsq
# slots, host folds mean/var per row into device buffers), norm (reads
# this row's mean/inv from the buffers — the per-row-parameter rule).
from std.math import rsqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def stats_kernel(x: Pointer[Float32, MutAnyOrigin],
                 ssum: Pointer[Float32, MutAnyOrigin],
                 ssq: Pointer[Float32, MutAnyOrigin],
                 c: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc_s: Float32 = Float32(0.0)
    var acc_q: Float32 = Float32(0.0)
    var i = lane
    while i < Int(c):
        var val = x.unsafe_offset(row * Int(c) + i)[]
        acc_s += val
        acc_q += val * val
        i += block_size
    ssum.unsafe_offset(row * block_size + lane)[] = acc_s
    ssq.unsafe_offset(row * block_size + lane)[] = acc_q


def norm_kernel(x: Pointer[Float32, MutAnyOrigin],
                g: Pointer[Float32, MutAnyOrigin],
                bt: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                meanbuf: Pointer[Float32, MutAnyOrigin],
                invbuf: Pointer[Float32, MutAnyOrigin],
                c: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var mean = meanbuf.unsafe_offset(row)[]
    var inv = invbuf.unsafe_offset(row)[]
    var i = lane
    while i < Int(c):
        var normed = (x.unsafe_offset(row * Int(c) + i)[] - mean) * inv
        dst.unsafe_offset(row * Int(c) + i)[] = normed * g.unsafe_offset(i)[] + bt.unsafe_offset(i)[]
        i += block_size


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [[1,2,3,4],[-1,0,0,1]], w=1, b=0, eps=1e-5
    # row0: mean=2.5, var=1.25, inv=sqrt(1/1.25001); out = [(1-2.5)inv, ...]
    comptime n0 = 2
    comptime c0 = 4
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0 * c0)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](c0)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](c0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.0)
    hx[4] = Float32(-1.0)
    hx[5] = Float32(0.0)
    hx[6] = Float32(0.0)
    hx[7] = Float32(1.0)
    for i in range(c0):
        hw[i] = Float32(1.0)
        hb[i] = Float32(0.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0 * c0)
    var dw = ctx.enqueue_create_buffer[DType.float32](c0)
    var dbb = ctx.enqueue_create_buffer[DType.float32](c0)
    var dout = ctx.enqueue_create_buffer[DType.float32](n0 * c0)
    var dss = ctx.enqueue_create_buffer[DType.float32](n0 * block_size)
    var dsq = ctx.enqueue_create_buffer[DType.float32](n0 * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dbb, src_buf=hb)
    ctx.enqueue_function[stats_kernel](dx, dss, dsq, Int32(c0),
        grid_dim=n0, block_dim=block_size)
    var hss = ctx.enqueue_create_host_buffer[DType.float32](n0 * block_size)
    var hsq = ctx.enqueue_create_host_buffer[DType.float32](n0 * block_size)
    ctx.enqueue_copy(dst_buf=hss, src_buf=dss)
    ctx.enqueue_copy(dst_buf=hsq, src_buf=dsq)
    ctx.synchronize()
    var means = ctx.enqueue_create_host_buffer[DType.float32](n0)
    var invs = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    for row in range(n0):
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for l in range(block_size):
            s += Float64(hss[row * block_size + l])
            q += Float64(hsq[row * block_size + l])
        var mean = s / Float64(c0)
        var varr = q / Float64(c0) - mean * mean
        means[row] = Float32(mean)
        invs[row] = Float32(rsqrt(varr + 1e-5))
    var dmean = ctx.enqueue_create_buffer[DType.float32](n0)
    var dinv = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=dmean, src_buf=means)
    ctx.enqueue_copy(dst_buf=dinv, src_buf=invs)
    ctx.enqueue_function[norm_kernel](dx, dw, dbb, dout, dmean, dinv, Int32(c0),
        grid_dim=n0, block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n0 * c0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dout)
    ctx.synchronize()
    var worst = Float32(0)
    for row in range(n0):
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for i in range(c0):
            var val = Float64(hx[row * c0 + i])
            s += val
            q += val * val
        var mean = s / Float64(c0)
        var varr = q / Float64(c0) - mean * mean
        var inv = rsqrt(varr + 1e-5)
        for i in range(c0):
            var want = Float32((Float64(hx[row * c0 + i]) - mean) * inv * Float64(hw[i]) + Float64(hb[i]))
            var err = hd[row * c0 + i] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 0 ok (worst ", worst, ") got ", hd[0], hd[1], hd[2], hd[3])
    if worst > 1e-5:
        print("FAILED")
        return
    # Case 1: random N=8, C=257 (odd), gamma/beta random
    var n = 8
    var c = 257
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n * c)
    var hwa = ctx.enqueue_create_host_buffer[DType.float32](c)
    var hba = ctx.enqueue_create_host_buffer[DType.float32](c)
    ctx.synchronize()
    var rng_state: UInt64 = 0xC541C541C
    for i in range(n * c):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    for i in range(c):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hwa[i] = Float32((rng_state >> 33) % 1500) / 1000.0 + 0.5
        hb[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var da = ctx.enqueue_create_buffer[DType.float32](n * c)
    var dwa = ctx.enqueue_create_buffer[DType.float32](c)
    var dba = ctx.enqueue_create_buffer[DType.float32](c)
    var doua = ctx.enqueue_create_buffer[DType.float32](n * c)
    var dssa = ctx.enqueue_create_buffer[DType.float32](n * block_size)
    var dsqa = ctx.enqueue_create_buffer[DType.float32](n * block_size)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=dwa, src_buf=hwa)
    ctx.enqueue_copy(dst_buf=dba, src_buf=hba)
    ctx.enqueue_function[stats_kernel](da, dssa, dsqa, Int32(c),
        grid_dim=n, block_dim=block_size)
    var hssa = ctx.enqueue_create_host_buffer[DType.float32](n * block_size)
    var hsqa = ctx.enqueue_create_host_buffer[DType.float32](n * block_size)
    ctx.enqueue_copy(dst_buf=hssa, src_buf=dssa)
    ctx.enqueue_copy(dst_buf=hsqa, src_buf=dsqa)
    ctx.synchronize()
    var meansa = ctx.enqueue_create_host_buffer[DType.float32](n)
    var invsa = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    for row in range(n):
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for l in range(block_size):
            s += Float64(hssa[row * block_size + l])
            q += Float64(hsqa[row * block_size + l])
        var mean = s / Float64(c)
        var varr = q / Float64(c) - mean * mean
        meansa[row] = Float32(mean)
        invsa[row] = Float32(rsqrt(varr + 1e-5))
    var dmeana = ctx.enqueue_create_buffer[DType.float32](n)
    var dinva = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dmeana, src_buf=meansa)
    ctx.enqueue_copy(dst_buf=dinva, src_buf=invsa)
    ctx.enqueue_function[norm_kernel](da, dwa, dba, doua, dmeana, dinva, Int32(c),
        grid_dim=n, block_dim=block_size)
    var hda = ctx.enqueue_create_host_buffer[DType.float32](n * c)
    ctx.enqueue_copy(dst_buf=hda, src_buf=doua)
    ctx.synchronize()
    worst = Float32(0)
    for row in range(n):
        var s: Float64 = 0.0
        var q: Float64 = 0.0
        for i in range(c):
            var val = Float64(ha[row * c + i])
            s += val
            q += val * val
        var mean = s / Float64(c)
        var varr = q / Float64(c) - mean * mean
        var inv = rsqrt(varr + 1e-5)
        for i in range(c):
            var want = Float32((Float64(ha[row * c + i]) - mean) * inv * Float64(hwa[i]) + Float64(hba[i]))
            var err = hda[row * c + i] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 1e-5:
        print("FAILED")
        return
    print("layer-normalization mojo: all ok")
