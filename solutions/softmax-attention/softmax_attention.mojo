# Softmax attention (LeetGPU #6) — Modular Mojo GPU kernels on the GB10.
# out = softmax(Q K^T / sqrt(d), dim=1) V. Mojo 1.2.0, max.gpu API.
# Two-pass per-row scheme (no smem/atomics):
#   kernel 1 (rowmax): one block per query row; lanes stride the N keys,
#     each computing the max score over its stride into a per-lane slot;
#     host folds the row max.
#   kernel 2 (rowout): one thread per (row, d-col); recomputes the
#     scores (d MACs each), accumulates exp(s - m) weights and the
#     weighted V sum, normalizes by the weight sum. O(M*N*d) score
#     recompute — fine for the verification sizes; the Triton flash
#     kernel is the production structure.
from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def rowmax_kernel(q: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  part: Pointer[Float32, MutAnyOrigin],
                  m: Int32, n: Int32, d: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var scale = 1.0 / sqrt(Float32(d))
    var mrow = Float32(-1e30)
    var i = lane
    while i < Int(n):
        var s: Float32 = Float32(0.0)
        var j: Int32 = 0
        while j < d:
            s += q.unsafe_offset(row * Int(d) + Int(j))[] * k.unsafe_offset(Int(i) * Int(d) + Int(j))[]
            j += 1
        s *= scale
        if s > mrow:
            mrow = s
        i += block_size
    part.unsafe_offset(row * block_size + lane)[] = mrow


def rowout_kernel(q: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  v: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin],
                  rowmax: Pointer[Float32, MutAnyOrigin],
                  m: Int32, n: Int32, d: Int32):
    var row = Int(block_idx.y)
    var col = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var scale = 1.0 / sqrt(Float32(d))
    if col < Int(d):
        var m = rowmax.unsafe_offset(row)[]
        var acc: Float32 = Float32(0.0)
        var lsum: Float32 = Float32(0.0)
        var i: Int32 = 0
        while i < n:
            var s: Float32 = Float32(0.0)
            var j: Int32 = 0
            while j < d:
                s += q.unsafe_offset(row * Int(d) + Int(j))[] * k.unsafe_offset(Int(i) * Int(d) + Int(j))[]
                j += 1
            s = exp(s * scale - m)
            lsum += s
            acc += s * v.unsafe_offset(Int(i) * Int(d) + col)[]
            i += 1
        dst.unsafe_offset(row * Int(d) + col)[] = acc / lsum


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example (identity Q/K rows -> attention picks its own V row)
    # Q row0 = e1: scores [1/2, 0, 0] -> softmax ~[0.876, 0.062, 0.062]... wait
    # scale = 1/sqrt(4) = 0.5: scores = [0.5, 0, 0] -> softmax: e^0.5=1.6487,
    # e^0=1, e^0=1 -> [0.4519, 0.2740, 0.2740]; out = 0.4519*[1,2,3,4] +
    # 0.2740*[5,6,7,8] + 0.2740*[9,10,11,12] = [4.463, 5.385, 6.306, 7.228]
    # row1 = e2: scores [0, 0.5, 0] -> same shape -> [5.385? ...] compute via torch
    comptime m0 = 2
    comptime n0 = 3
    comptime d0 = 4
    var hq = ctx.enqueue_create_host_buffer[DType.float32](m0 * d0)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](n0 * d0)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](n0 * d0)
    ctx.synchronize()
    hq[0] = Float32(1.0)
    hq[1] = Float32(0.0)
    hq[2] = Float32(0.0)
    hq[3] = Float32(0.0)
    hq[4] = Float32(0.0)
    hq[5] = Float32(1.0)
    hq[6] = Float32(0.0)
    hq[7] = Float32(0.0)
    hk[0] = Float32(1.0)
    hk[1] = Float32(0.0)
    hk[2] = Float32(0.0)
    hk[3] = Float32(0.0)
    hk[4] = Float32(0.0)
    hk[5] = Float32(1.0)
    hk[6] = Float32(0.0)
    hk[7] = Float32(0.0)
    hk[8] = Float32(0.0)
    hk[9] = Float32(0.0)
    hk[10] = Float32(1.0)
    hk[11] = Float32(0.0)
    hv[0] = Float32(1.0)
    hv[1] = Float32(2.0)
    hv[2] = Float32(3.0)
    hv[3] = Float32(4.0)
    hv[4] = Float32(5.0)
    hv[5] = Float32(6.0)
    hv[6] = Float32(7.0)
    hv[7] = Float32(8.0)
    hv[8] = Float32(9.0)
    hv[9] = Float32(10.0)
    hv[10] = Float32(11.0)
    hv[11] = Float32(12.0)
    var dq = ctx.enqueue_create_buffer[DType.float32](m0 * d0)
    var dk = ctx.enqueue_create_buffer[DType.float32](n0 * d0)
    var dv = ctx.enqueue_create_buffer[DType.float32](n0 * d0)
    var dp = ctx.enqueue_create_buffer[DType.float32](m0 * block_size)
    var drmax = ctx.enqueue_create_buffer[DType.float32](m0)
    var dout = ctx.enqueue_create_buffer[DType.float32](m0 * d0)
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.enqueue_function[rowmax_kernel](dq, dk, dp, Int32(m0), Int32(n0), Int32(d0),
        grid_dim=m0, block_dim=block_size)
    var hpr = ctx.enqueue_create_host_buffer[DType.float32](m0 * block_size)
    ctx.enqueue_copy(dst_buf=hpr, src_buf=dp)
    ctx.synchronize()
    var drmaxh = ctx.enqueue_create_host_buffer[DType.float32](m0)
    ctx.synchronize()
    for row in range(m0):
        var mx = Float32(-1e30)
        for l in range(block_size):
            if hpr[row * block_size + l] > mx:
                mx = hpr[row * block_size + l]
        drmaxh[row] = mx
    ctx.enqueue_copy(dst_buf=drmax, src_buf=drmaxh)
    ctx.enqueue_function[rowout_kernel](dq, dk, dv, dout, drmax,
        Int32(m0), Int32(n0), Int32(d0),
        grid_dim=(ceildiv(d0, 16), m0), block_dim=(16, 1))
    var hd = ctx.enqueue_create_host_buffer[DType.float32](m0 * d0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dout)
    ctx.synchronize()
    # host reference (fp64)
    var worst = Float32(0)
    for row in range(m0):
        var m = Float32(-1e30)
        var scores = ctx.enqueue_create_host_buffer[DType.float32](n0)
        ctx.synchronize()
        for i in range(n0):
            var s: Float64 = 0.0
            for j in range(d0):
                s += Float64(hq[row * d0 + j]) * Float64(hk[i * d0 + j])
            s *= Float64(0.5)
            scores[i] = Float32(s)
            if s > Float64(m):
                m = Float32(s)
        var sum: Float64 = 0.0
        for i in range(n0):
            sum += exp(Float64(scores[i]) - Float64(m))
        for col in range(d0):
            var acc: Float64 = 0.0
            for i in range(n0):
                acc += exp(Float64(scores[i]) - Float64(m)) * Float64(hv[i * d0 + col])
            var want = Float32(acc / sum)
            var err = hd[row * d0 + col] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 0 ok (worst ", worst, ") got ", hd[0], hd[1], hd[2], hd[3])
    if worst > 1e-4:
        print("FAILED")
        return
    # Case 1: random 16x8x8 vs host reference
    var m = 16
    var n = 8
    var d = 8
    var ha = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](n * d)
    var hc = ctx.enqueue_create_host_buffer[DType.float32](n * d)
    ctx.synchronize()
    var rng_state: UInt64 = 0xA541A541A
    for i in range(m * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 10000.0 - 0.1
    for i in range(n * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 2000) / 10000.0 - 0.1
    for i in range(n * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hc[i] = Float32((rng_state >> 33) % 2000) / 10000.0 - 0.1
    var dqa = ctx.enqueue_create_buffer[DType.float32](m * d)
    var dka = ctx.enqueue_create_buffer[DType.float32](n * d)
    var dva = ctx.enqueue_create_buffer[DType.float32](n * d)
    var dpa = ctx.enqueue_create_buffer[DType.float32](m * block_size)
    var drma = ctx.enqueue_create_buffer[DType.float32](m)
    var douta = ctx.enqueue_create_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=dqa, src_buf=ha)
    ctx.enqueue_copy(dst_buf=dka, src_buf=hb)
    ctx.enqueue_copy(dst_buf=dva, src_buf=hc)
    ctx.enqueue_function[rowmax_kernel](dqa, dka, dpa, Int32(m), Int32(n), Int32(d),
        grid_dim=m, block_dim=block_size)
    var hpa = ctx.enqueue_create_host_buffer[DType.float32](m * block_size)
    ctx.enqueue_copy(dst_buf=hpa, src_buf=dpa)
    ctx.synchronize()
    var hrma = ctx.enqueue_create_host_buffer[DType.float32](m)
    ctx.synchronize()
    for row in range(m):
        var mx = Float32(-1e30)
        for l in range(block_size):
            if hpa[row * block_size + l] > mx:
                mx = hpa[row * block_size + l]
        hrma[row] = mx
    ctx.enqueue_copy(dst_buf=drma, src_buf=hrma)
    ctx.enqueue_function[rowout_kernel](dqa, dka, dva, douta, drma,
        Int32(m), Int32(n), Int32(d),
        grid_dim=(ceildiv(d, 16), m), block_dim=(16, 1))
    var hda = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=hda, src_buf=douta)
    ctx.synchronize()
    worst = Float32(0)
    var scale = 1.0 / sqrt(Float32(d))
    for row in range(m):
        var scores = ctx.enqueue_create_host_buffer[DType.float32](n)
        ctx.synchronize()
        var mx = Float32(-1e30)
        for i in range(n):
            var s: Float64 = 0.0
            for j in range(d):
                s += Float64(ha[row * d + j]) * Float64(hb[i * d + j])
            s *= Float64(scale)
            scores[i] = Float32(s)
            if s > Float64(mx):
                mx = Float32(s)
        var sum: Float64 = 0.0
        for i in range(n):
            sum += exp(Float64(scores[i]) - Float64(mx))
        for col in range(d):
            var acc: Float64 = 0.0
            for i in range(n):
                acc += exp(Float64(scores[i]) - Float64(mx)) * Float64(hc[i * d + col])
            var want = Float32(acc / sum)
            var err = hda[row * d + col] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 1 ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    print("softmax-attention mojo: all ok")
