# Attention with linear biases (LeetGPU #55) — Modular Mojo GPU kernel
# on the GB10. attn = softmax_dim1(Q·K^T/sqrt(d) + alpha*(m-n)) @ V.
# Two-pass per query row (no smem/atomics on this driver path), the
# softmax-attention #6 structure with the ALiBi bias folded into the
# score recompute: rowmax kernel (per-lane max over stride), then a
# rowout kernel (one thread per (row, d-col) recomputing scores,
# accumulating exp-weights and the weighted V sum). Mojo 1.2.0, max.gpu.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def rowmax_kernel(q: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  part: Pointer[Float32, MutAnyOrigin],
                  m: Int32, n: Int32, d: Int32, alpha: Float32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var scale = 1.0 / sqrt(Float32(d))
    var mrow = Float32(-1e30)
    var i = lane
    while i < Int(n):
        var s: Float32 = Float32(0.0)
        var j: Int32 = 0
        while j < d:
            s += q.unsafe_offset(row * Int(d) + Int(j))[] *
                 k.unsafe_offset(Int(i) * Int(d) + Int(j))[]
            j += 1
        s = s * scale + alpha * (Float32(row) - Float32(i))
        if s > mrow:
            mrow = s
        i += block_size
    part.unsafe_offset(row * block_size + lane)[] = mrow


def rowout_kernel(q: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  v: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin],
                  rowmax: Pointer[Float32, MutAnyOrigin],
                  m: Int32, n: Int32, d: Int32, alpha: Float32):
    var row = Int(block_idx.y)
    var col = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var scale = 1.0 / sqrt(Float32(d))
    if col < Int(d):
        var mx = rowmax.unsafe_offset(row)[]
        var acc: Float32 = Float32(0.0)
        var lsum: Float32 = Float32(0.0)
        var i: Int32 = 0
        while i < n:
            var s: Float32 = Float32(0.0)
            var j: Int32 = 0
            while j < d:
                s += q.unsafe_offset(row * Int(d) + Int(j))[] *
                     k.unsafe_offset(Int(i) * Int(d) + Int(j))[]
                j += 1
            s = exp(s * scale + alpha * (Float32(row) - Float32(i)) - mx)
            lsum += s
            acc += s * v.unsafe_offset(Int(i) * Int(d) + col)[]
            i += 1
        dst.unsafe_offset(row * Int(d) + col)[] = acc / lsum


def run_case[m: Int, n: Int, d: Int](ctx: DeviceContext, seed: UInt64,
        alpha: Float64) raises -> Bool:
    comptime nq = m * d
    comptime nk = n * d
    var hq = ctx.enqueue_create_host_buffer[DType.float32](nq)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](nk)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](nk)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nq):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hq[i] = Float32((rng_state >> 33) % 200) / 1000.0 - 0.1
    for i in range(nk):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hk[i] = Float32((rng_state >> 33) % 200) / 1000.0 - 0.1
    for i in range(nk):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hv[i] = Float32((rng_state >> 33) % 200) / 1000.0 - 0.1
    var dq = ctx.enqueue_create_buffer[DType.float32](nq)
    var dk = ctx.enqueue_create_buffer[DType.float32](nk)
    var dv = ctx.enqueue_create_buffer[DType.float32](nk)
    var dp = ctx.enqueue_create_buffer[DType.float32](m * block_size)
    var dout = ctx.enqueue_create_buffer[DType.float32](nq)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.enqueue_function[rowmax_kernel](dq, dk, dp, Int32(m), Int32(n),
        Int32(d), Float32(alpha), grid_dim=m, block_dim=block_size)
    var hpr = ctx.enqueue_create_host_buffer[DType.float32](m * block_size)
    ctx.enqueue_copy(dst_buf=hpr, src_buf=dp)
    ctx.synchronize()
    var drmaxh = ctx.enqueue_create_host_buffer[DType.float32](m)
    ctx.synchronize()
    for row in range(m):
        var mx = Float32(-1e30)
        for l in range(block_size):
            if hpr[row * block_size + l] > mx:
                mx = hpr[row * block_size + l]
        drmaxh[row] = mx
    var drmax = ctx.enqueue_create_buffer[DType.float32](m)
    ctx.enqueue_copy(dst_buf=drmax, src_buf=drmaxh)
    ctx.enqueue_function[rowout_kernel](dq, dk, dv, dout, drmax, Int32(m),
        Int32(n), Int32(d), Float32(alpha),
        grid_dim=(ceildiv(d, 16), m), block_dim=(16, 1))
    var ho = ctx.enqueue_create_host_buffer[DType.float32](nq)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # fp64 host reference
    var worst: Float64 = 0.0
    for row in range(m):
        var scores = ctx.enqueue_create_host_buffer[DType.float64](n)
        ctx.synchronize()
        var mx: Float64 = -1e300
        for i in range(n):
            var s: Float64 = 0.0
            for j in range(d):
                s += Float64(hq[row * d + j]) * Float64(hk[i * d + j])
            s = s / sqrt(Float64(d)) + alpha * (Float64(row) - Float64(i))
            scores[i] = s
            if s > mx:
                mx = s
        var sum: Float64 = 0.0
        for i in range(n):
            sum += exp(Float64(scores[i]) - mx)
        for col in range(d):
            var acc: Float64 = 0.0
            for i in range(n):
                acc += exp(Float64(scores[i]) - mx) / sum * Float64(hv[i * d + col])
            var err = Float64(ho[row * d + col]) - acc
            if err < 0: err = -err
            if err > worst: worst = err
    print("case ", m, "x", n, "x", d, " alpha=", alpha, " ok (worst ", worst,
          ")")
    return worst < 1e-3


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 4](ctx, 0x1111111, 0.5):
        print("FAILED")
        return
    if not run_case[3, 4, 2](ctx, 0x2222222, 1.0):
        print("FAILED")
        return
    if not run_case[4, 8, 8](ctx, 0x3333333, 0.1):
        print("FAILED")
        return
    if not run_case[64, 128, 32](ctx, 0x4444444, 0.5):
        print("FAILED")
        return
    print("attn-w-linear-bias mojo: all ok")
