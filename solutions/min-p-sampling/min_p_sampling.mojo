# Min-P sampling (LeetGPU #104) — Modular Mojo GPU kernels on the GB10.
# Row-wise min-p filter: shifted exp (row max), threshold at min_p,
# renormalize over survivors. Mojo 1.2.0, max.gpu API.
# Kernel scheme (no atomics/smem): each row's chunks processed with
# per-lane slots; host folds the per-row max and sum (B small in the
# self-check). Kernels: rowmax (per-lane local max), maskexp (thresholded
# exps into the out buffer), rowsum (per-lane partial sums over the
# masked exps), norm (divide by the row sum).
from std.math import ceildiv, exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def rowmax_kernel(x: Pointer[Float32, MutAnyOrigin],
                  part: Pointer[Float32, MutAnyOrigin],
                  v: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var m = Float32(-1e30)
    var i = lane
    while i < Int(v):
        var val = x.unsafe_offset(row * Int(v) + i)[]
        if val > m:
            m = val
        i += block_size
    part.unsafe_offset(row * block_size + lane)[] = m


def maskexp_kernel(x: Pointer[Float32, MutAnyOrigin],
                   mbuf: Pointer[Float32, MutAnyOrigin],
                   dst: Pointer[Float32, MutAnyOrigin],
                   v: Int32, min_p: Float32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var m = mbuf.unsafe_offset(row)[]
    var i = lane
    while i < Int(v):
        var e = exp(x.unsafe_offset(row * Int(v) + i)[] - m)
        if e < min_p:
            e = 0.0
        dst.unsafe_offset(row * Int(v) + i)[] = e
        i += block_size


def rowsum_kernel(o: Pointer[Float32, MutAnyOrigin],
                  part: Pointer[Float32, MutAnyOrigin],
                  v: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Float32 = Float32(0.0)
    var i = lane
    while i < Int(v):
        acc += o.unsafe_offset(row * Int(v) + i)[]
        i += block_size
    part.unsafe_offset(row * block_size + lane)[] = acc


def norm_kernel(o: Pointer[Float32, MutAnyOrigin],
                sbuf: Pointer[Float32, MutAnyOrigin], v: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var s = sbuf.unsafe_offset(row)[]
    var i = lane
    while i < Int(v):
        o.unsafe_offset(row * Int(v) + i)[] = o.unsafe_offset(row * Int(v) + i)[] / s
        i += block_size


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [[1,2,3,4],[-1,0,1,-2]], min_p=0.1
    # row0: m=4, exps=[e^-3,e^-2,e^-1,1]=[0.0498,0.1353,0.3679,1]; keep >= 0.1:
    # [0, 0.1353, 0.3679, 1], sum=1.5032 -> [0, 0.09, 0.2447, 0.6652]
    # row1: m=1, exps=[e^-2,1,e^0,e^-3]=[0.1353,1,1,0.0498]; keep: [0.1353,1,1,0],
    # sum=2.1353 -> [0.0634, 0.4683, 0.4683, 0]
    comptime b0 = 2
    comptime v0 = 4
    var hx = ctx.enqueue_create_host_buffer[DType.float32](b0 * v0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.0)
    hx[4] = Float32(-1.0)
    hx[5] = Float32(0.0)
    hx[6] = Float32(1.0)
    hx[7] = Float32(-2.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](b0 * v0)
    var dp = ctx.enqueue_create_buffer[DType.float32](b0 * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[rowmax_kernel](dx, dp, Int32(v0),
        grid_dim=b0, block_dim=block_size)
    var hp = ctx.enqueue_create_host_buffer[DType.float32](b0 * block_size)
    ctx.enqueue_copy(dst_buf=hp, src_buf=dp)
    ctx.synchronize()
    var ddst = ctx.enqueue_create_buffer[DType.float32](b0 * v0)
    var dms = ctx.enqueue_create_buffer[DType.float32](b0)
    var row_ms = ctx.enqueue_create_host_buffer[DType.float32](b0)
    ctx.synchronize()
    for row in range(b0):
        var m = Float32(-1e30)
        for l in range(block_size):
            if hp[row * block_size + l] > m:
                m = hp[row * block_size + l]
        row_ms[row] = m
    ctx.enqueue_copy(dst_buf=dms, src_buf=row_ms)
    # one launch processes all rows, each reading its own max from dms
    ctx.enqueue_function[maskexp_kernel](dx, dms, ddst, Int32(v0),
        Float32(0.1), grid_dim=b0, block_dim=block_size)
    var dp2 = ctx.enqueue_create_buffer[DType.float32](b0 * block_size)
    ctx.enqueue_function[rowsum_kernel](ddst, dp2, Int32(v0),
        grid_dim=b0, block_dim=block_size)
    var hp2 = ctx.enqueue_create_host_buffer[DType.float32](b0 * block_size)
    ctx.enqueue_copy(dst_buf=hp2, src_buf=dp2)
    ctx.synchronize()
    var row_sums = ctx.enqueue_create_host_buffer[DType.float32](b0)
    ctx.synchronize()
    for row in range(b0):
        var acc: Float64 = 0.0
        for l in range(block_size):
            acc += Float64(hp2[row * block_size + l])
        row_sums[row] = Float32(acc)
    var dss = ctx.enqueue_create_buffer[DType.float32](b0)
    ctx.enqueue_copy(dst_buf=dss, src_buf=row_sums)
    ctx.enqueue_function[norm_kernel](ddst, dss, Int32(v0),
        grid_dim=b0, block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](b0 * v0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=ddst)
    ctx.synchronize()
    # host reference
    var worst = Float32(0)
    for row in range(b0):
        var m = hx[row * v0 + 0]
        for j in range(1, v0):
            if hx[row * v0 + j] > m:
                m = hx[row * v0 + j]
        var esum: Float64 = 0.0
        for j in range(v0):
            var e = exp(Float64(hx[row * v0 + j]) - Float64(m))
            if e < 0.1:
                e = 0.0
            esum += e
        for j in range(v0):
            var e = exp(Float64(hx[row * v0 + j]) - Float64(m))
            if e < 0.1:
                e = 0.0
            var want = Float32(e / esum)
            var err = hd[row * v0 + j] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 0 ok (worst ", worst, ") got ", hd[0], hd[1], hd[2], hd[3])
    if worst > 1e-5:
        print("FAILED")
        return
    # Case 1: random B=3, V=1000 (odd), min_p=0.05
    var b = 3
    var v = 1000
    var ha = ctx.enqueue_create_host_buffer[DType.float32](b * v)
    ctx.synchronize()
    var rng_state: UInt64 = 0x854185418
    for i in range(b * v):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](b * v)
    var dpa = ctx.enqueue_create_buffer[DType.float32](b * block_size)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[rowmax_kernel](da, dpa, Int32(v),
        grid_dim=b, block_dim=block_size)
    var hpa = ctx.enqueue_create_host_buffer[DType.float32](b * block_size)
    ctx.enqueue_copy(dst_buf=hpa, src_buf=dpa)
    ctx.synchronize()
    var dd1 = ctx.enqueue_create_buffer[DType.float32](b * v)
    var dms1 = ctx.enqueue_create_buffer[DType.float32](b)
    var row_ms1 = ctx.enqueue_create_host_buffer[DType.float32](b)
    ctx.synchronize()
    for row in range(b):
        var m = Float32(-1e30)
        for l in range(block_size):
            if hpa[row * block_size + l] > m:
                m = hpa[row * block_size + l]
        row_ms1[row] = m
    ctx.enqueue_copy(dst_buf=dms1, src_buf=row_ms1)
    ctx.enqueue_function[maskexp_kernel](da, dms1, dd1, Int32(v),
        Float32(0.05), grid_dim=b, block_dim=block_size)
    var dpa2 = ctx.enqueue_create_buffer[DType.float32](b * block_size)
    ctx.enqueue_function[rowsum_kernel](dd1, dpa2, Int32(v),
        grid_dim=b, block_dim=block_size)
    var hpa2 = ctx.enqueue_create_host_buffer[DType.float32](b * block_size)
    ctx.enqueue_copy(dst_buf=hpa2, src_buf=dpa2)
    ctx.synchronize()
    var row_sums1 = ctx.enqueue_create_host_buffer[DType.float32](b)
    ctx.synchronize()
    for row in range(b):
        var acc: Float64 = 0.0
        for l in range(block_size):
            acc += Float64(hpa2[row * block_size + l])
        row_sums1[row] = Float32(acc)
    var dss1 = ctx.enqueue_create_buffer[DType.float32](b)
    ctx.enqueue_copy(dst_buf=dss1, src_buf=row_sums1)
    ctx.enqueue_function[norm_kernel](dd1, dss1, Int32(v),
        grid_dim=b, block_dim=block_size)
    var hd1 = ctx.enqueue_create_host_buffer[DType.float32](b * v)
    ctx.enqueue_copy(dst_buf=hd1, src_buf=dd1)
    ctx.synchronize()
    worst = Float32(0)
    for row in range(b):
        var m = ha[row * v + 0]
        for j in range(1, v):
            if ha[row * v + j] > m:
                m = ha[row * v + j]
        var esum: Float64 = 0.0
        for j in range(v):
            var e = exp(Float64(ha[row * v + j]) - Float64(m))
            if e < 0.05:
                e = 0.0
            esum += e
        for j in range(v):
            var e = exp(Float64(ha[row * v + j]) - Float64(m))
            if e < 0.05:
                e = 0.0
            var want = Float32(e / esum)
            var err = hd1[row * v + j] - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case 1 b=", b, " ok (worst ", worst, ")")
    if worst > 1e-5:
        print("FAILED")
        return
    print("min-p-sampling mojo: all ok")
