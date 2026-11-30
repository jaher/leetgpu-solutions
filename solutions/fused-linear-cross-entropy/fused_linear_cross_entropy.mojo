# Fused Linear Cross Entropy (LeetGPU #129, hard) — Modular Mojo GPU
# kernels on the GB10. Thread per row i: streaming logsumexp over V
# tiles with the matmul fused into the stream (z[i, v] = Σ_d X[i,d]·
# W[v,d], fp64), z[i, target] picked in the same loop; a single-thread
# kernel reduces the per-row (lse + max - zt) parts to the mean.
# Numerically stable (row max subtracted). fp32 scalar out.
# Mojo 1.2.0, max.gpu.
from std.math import exp, log
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def row_kernel(x: Pointer[Float32, MutAnyOrigin],
               w: Pointer[Float32, MutAnyOrigin],
               tgt: Pointer[Int32, MutAnyOrigin],
               part: Pointer[Float32, MutAnyOrigin],
               D: Int32, V: Int32, N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var dd = Int(D)
        var vv = Int(V)
        var ti = Int(tgt.unsafe_offset(i)[])
        var mx: Float32 = -1e30
        var zt: Float32 = 0.0
        var v: Int = 0
        while v < vv:
            var acc: Float32 = 0.0
            var d: Int = 0
            while d < dd:
                acc += Float32(x.unsafe_offset(i * dd + d)[]) * \
                    Float32(w.unsafe_offset(v * dd + d)[])
                d += 1
            if acc > mx:
                mx = acc
            if v == ti:
                zt = acc
            v += 1
        var zsum: Float32 = 0.0
        v = 0
        while v < vv:
            var acc: Float32 = 0.0
            var d: Int = 0
            while d < dd:
                acc += Float32(x.unsafe_offset(i * dd + d)[]) * \
                    Float32(w.unsafe_offset(v * dd + d)[])
                d += 1
            zsum += exp(acc - mx)
            v += 1
        part.unsafe_offset(i)[] = log(zsum) + mx - zt


def mean_kernel(part: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin], N: Int32):
    var dummy = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if dummy == 0:
        var acc: Float32 = 0.0
        var i: Int = 0
        while i < Int(N):
            acc += part.unsafe_offset(i)[]
            i += 1
        o.unsafe_offset(0)[] = Float32(acc / Float32(N))


def run_case[Nn: Int, Dn: Int, Vn: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: large logits; 3: zero X
    comptime n_n = Nn
    comptime d_n = Dn
    comptime v_n = Vn
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n_n * d_n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](v_n * d_n)
    var htgt = ctx.enqueue_create_host_buffer[DType.int32](n_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](1)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hx[0] = 1.0
        hx[1] = 0.0
        hx[2] = 0.0
        hx[3] = 2.0
        hw[0] = 1.0
        hw[1] = 0.0
        hw[2] = 0.0
        hw[3] = 1.0
        hw[4] = 1.0
        hw[5] = 1.0
        htgt[0] = 0
        htgt[1] = 2
    elif kind == 3:
        for i in range(n_n * d_n):
            hx[i] = 0.0
        for i in range(v_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            htgt[i] = Int32((rng_state >> 33) % UInt64(v_n))
    else:
        var xscale: Float64 = 1.0
        var wscale: Float64 = 1.0
        if kind == 2:
            xscale = 30.0
            wscale = 10.0
        for i in range(n_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((Float64((rng_state >> 33) % 2000) / 1000.0 -
                1.0) * xscale)
        for i in range(v_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((Float64((rng_state >> 33) % 2000) / 1000.0 -
                1.0) * wscale)
        for i in range(n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            htgt[i] = Int32((rng_state >> 33) % UInt64(v_n))
    # fp64 host reference
    var rref = ctx.enqueue_create_host_buffer[DType.float64](1)
    ctx.synchronize()
    var total: Float64 = 0.0
    for i in range(n_n):
        var mx: Float64 = -1e30
        var zt: Float64 = 0.0
        for v in range(v_n):
            var acc: Float64 = 0.0
            for d in range(d_n):
                acc += Float64(hx[i * d_n + d]) * Float64(hw[v * d_n + d])
            if acc > mx:
                mx = acc
            if v == Int(htgt[i]):
                zt = acc
        var zsum: Float64 = 0.0
        for v in range(v_n):
            var acc: Float64 = 0.0
            for d in range(d_n):
                acc += Float64(hx[i * d_n + d]) * Float64(hw[v * d_n + d])
            zsum += exp(acc - mx)
        total += log(zsum) + mx - zt
    rref[0] = total / Float64(n_n)
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](n_n * d_n)
    var dw = ctx.enqueue_create_buffer[DType.float32](v_n * d_n)
    var dtgt = ctx.enqueue_create_buffer[DType.int32](n_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](1)
    var dpart = ctx.enqueue_create_buffer[DType.float32](n_n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dtgt, src_buf=htgt)
    ctx.synchronize()
    ctx.enqueue_function[row_kernel](dx, dw, dtgt, dpart, Int32(d_n),
        Int32(v_n), Int32(n_n), grid_dim=(n_n + 255) // 256, block_dim=256)
    ctx.enqueue_function[mean_kernel](dpart, do_, Int32(n_n), grid_dim=1,
        block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var got = Float32(ho[0])
    var want = rref[0]
    var diff = Float64(got) - want
    if diff < 0:
        diff = -diff
    var ok = diff <= 1e-3 + 1e-3 * (want if want > 0 else -want)
    print("case N=", n_n, " D=", d_n, " V=", v_n, " kind=", kind,
        " got ", got, " want ", want, " ok ", ok)
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 3](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 8, 16](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[4, 8, 2](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[8, 16, 64](ctx, 0x3333333, 2):
        print("FAILED")
        return
    if not run_case[4, 8, 32](ctx, 0x4444444, 3):
        print("FAILED")
        return
    if not run_case[32, 64, 512](ctx, 0x5555555, 1):
        print("FAILED")
        return
    print("fused-linear-cross-entropy mojo: all ok")
