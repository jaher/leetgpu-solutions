# Batch normalization (LeetGPU #40) — Modular Mojo GPU kernel on the GB10.
# Per-channel batchnorm over (N, C): biased var, eps inside sqrt,
# out = gamma*(x-mean)/sqrt(var+eps) + beta. Two-pass (no atomics):
# stats kernel (one block per channel, per-lane fp64 slots + host fold),
# then an elementwise normalize kernel reading the folded stats.
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv, sqrt
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def stats_kernel(x: Pointer[Float32, MutAnyOrigin],
                 ssum: Pointer[Float64, MutAnyOrigin],
                 ssq: Pointer[Float64, MutAnyOrigin],
                 n: Int32, c: Int32):
    # one block per channel; lanes stride the column, fp64 accumulate
    var ch = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var s: Float64 = 0.0
    var s2: Float64 = 0.0
    var i = lane
    while i < Int(n):
        var v = Float64(x.unsafe_offset(i * Int(c) + ch)[])
        s += v
        s2 += v * v
        i += block_size
    ssum.unsafe_offset(ch * block_size + lane)[] = s
    ssq.unsafe_offset(ch * block_size + lane)[] = s2


def norm_kernel(x: Pointer[Float32, MutAnyOrigin],
                g: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                mean: Pointer[Float64, MutAnyOrigin],
                invstd: Pointer[Float64, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                n: Int32, c: Int32):
    var col = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var row = Int(block_idx.y)
    if col < Int(c) and row < Int(n):
        var m = mean.unsafe_offset(col)[]
        var inv = invstd.unsafe_offset(col)[]
        var v = Float64(x.unsafe_offset(row * Int(c) + col)[])
        var res = Float64(g.unsafe_offset(col)[]) * (v - m) * inv \
            + Float64(b.unsafe_offset(col)[])
        o.unsafe_offset(row * Int(c) + col)[] = Float32(res)


def run_case[n: Int, c: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime nc = n * c
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nc)
    var hg = ctx.enqueue_create_host_buffer[DType.float32](c)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](c)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nc):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    for i in range(c):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hg[i] = Float32((rng_state >> 33) % 1500) / 1000.0 + 0.5
    for i in range(c):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    var dx = ctx.enqueue_create_buffer[DType.float32](nc)
    var dg = ctx.enqueue_create_buffer[DType.float32](c)
    var db = ctx.enqueue_create_buffer[DType.float32](c)
    var dss = ctx.enqueue_create_buffer[DType.float64](c * block_size)
    var dsq = ctx.enqueue_create_buffer[DType.float64](c * block_size)
    var dmean = ctx.enqueue_create_buffer[DType.float64](c)
    var dinv = ctx.enqueue_create_buffer[DType.float64](c)
    var dout = ctx.enqueue_create_buffer[DType.float32](nc)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dg, src_buf=hg)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_function[stats_kernel](dx, dss, dsq, Int32(n), Int32(c),
        grid_dim=c, block_dim=block_size)
    var hss = ctx.enqueue_create_host_buffer[DType.float64](c * block_size)
    var hsq = ctx.enqueue_create_host_buffer[DType.float64](c * block_size)
    ctx.enqueue_copy(dst_buf=hss, src_buf=dss)
    ctx.enqueue_copy(dst_buf=hsq, src_buf=dsq)
    ctx.synchronize()
    # host fold: mean and biased var per channel (fp64), invstd with eps
    var hmean = ctx.enqueue_create_host_buffer[DType.float64](c)
    var hinvs = ctx.enqueue_create_host_buffer[DType.float64](c)
    ctx.synchronize()
    comptime eps = 1e-5
    for ch in range(c):
        var s: Float64 = 0.0
        var s2: Float64 = 0.0
        for l in range(block_size):
            s += Float64(hss[ch * block_size + l])
            s2 += Float64(hsq[ch * block_size + l])
        var m = s / Float64(n)
        var varc = s2 / Float64(n) - m * m
        hmean[ch] = m
        hinvs[ch] = 1.0 / sqrt(varc + eps)
    ctx.enqueue_copy(dst_buf=dmean, src_buf=hmean)
    ctx.enqueue_copy(dst_buf=dinv, src_buf=hinvs)
    ctx.enqueue_function[norm_kernel](dx, dg, db, dmean, dinv, dout,
        Int32(n), Int32(c),
        grid_dim=(ceildiv(c, 16), n), block_dim=(16, 1))
    var ho = ctx.enqueue_create_host_buffer[DType.float32](nc)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # fp64 host reference
    var worst: Float64 = 0.0
    for ch in range(c):
        var s: Float64 = 0.0
        for i in range(n):
            s += Float64(hx[i * c + ch])
        var m = s / Float64(n)
        var v: Float64 = 0.0
        for i in range(n):
            var d = Float64(hx[i * c + ch]) - m
            v += d * d
        v = v / Float64(n)
        var inv = 1.0 / sqrt(v + eps)
        for i in range(n):
            var want = Float64(hg[ch]) * (Float64(hx[i * c + ch]) - m) * inv \
                + Float64(hb[ch])
            var err = Float64(ho[i * c + ch]) - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case n=", n, " c=", c, " ok (worst ", worst, ")")
    return worst < 1e-4


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[4, 3](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[100, 16](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[5000, 512](ctx, 0x4444444):
        print("FAILED")
        return
    print("batch-normalization mojo: all ok")
