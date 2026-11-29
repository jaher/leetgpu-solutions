# Softmax (LeetGPU #5) — Modular Mojo GPU kernels on the GB10.
# Global 1-D softmax over N; Mojo 1.2.0, max.gpu API. No float atomics
# and no smem in this driver path (established in the reduction round),
# so a multi-kernel structure with per-lane private slots:
#   k1: per-block max — every lane scans its stride, writes its private
#       local max to maxpart[bid*256+lane]; HOST folds 256 values.
#   k2: per-block exp partial sums, same slot layout; HOST folds.
#   k3: normalize with the two host scalars.
# (Host folds are on ≤256 floats — negligible; the three launches cost
# the same as any multi-pass softmax.)
from std.math import ceildiv, exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def max_kernel(x: Pointer[Float32, MutAnyOrigin],
               part: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * block_size
    var end = start + block_size
    if end > Int(n):
        end = Int(n)
    var m = Float32(-1e30)
    var i = start + lane
    while i < end:
        var v = x.unsafe_offset(i)[]
        if v > m:
            m = v
        i += block_size
    part.unsafe_offset(bid * block_size + lane)[] = m


def expsum_kernel(x: Pointer[Float32, MutAnyOrigin],
                  m: Float32,
                  part: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * block_size
    var end = start + block_size
    if end > Int(n):
        end = Int(n)
    var acc: Float32 = Float32(0.0)
    var i = start + lane
    while i < end:
        acc += exp(x.unsafe_offset(i)[] - m)
        i += block_size
    part.unsafe_offset(bid * block_size + lane)[] = acc


def norm_kernel(x: Pointer[Float32, MutAnyOrigin],
                m: Float32, s: Float32,
                dst: Pointer[Float32, MutAnyOrigin], n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        dst.unsafe_offset(tid)[] = exp(x.unsafe_offset(tid)[] - m) / s


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,2,3]
    comptime n0 = 3
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    # k1: max (1 block, 256 lanes)
    var dmaxpart = ctx.enqueue_create_buffer[DType.float32](block_size)
    ctx.enqueue_function[max_kernel](dx, dmaxpart, Int32(n0),
        grid_dim=1, block_dim=block_size)
    var hmaxpart = ctx.enqueue_create_host_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=hmaxpart, src_buf=dmaxpart)
    ctx.synchronize()
    var mx = hmaxpart[0]
    for i in range(1, block_size):
        if hmaxpart[i] > mx:
            mx = hmaxpart[i]
    # k2: exp partial sums
    var dsumpart = ctx.enqueue_create_buffer[DType.float32](block_size)
    ctx.enqueue_function[expsum_kernel](dx, Float32(mx), dsumpart, Int32(n0),
        grid_dim=1, block_dim=block_size)
    var hsumpart = ctx.enqueue_create_host_buffer[DType.float32](block_size)
    ctx.enqueue_copy(dst_buf=hsumpart, src_buf=dsumpart)
    ctx.synchronize()
    var sx: Float64 = 0.0
    for i in range(block_size):
        sx += Float64(hsumpart[i])
    # k3: normalize
    var ddst = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_function[norm_kernel](dx, Float32(mx), Float32(sx), ddst, Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=ddst)
    ctx.synchronize()
    # host reference
    var m0 = hx[0]
    for i in range(1, n0):
        if hx[i] > m0:
            m0 = hx[i]
    var s0: Float64 = 0.0
    for i in range(n0):
        s0 += exp(Float64(hx[i]) - Float64(m0))
    var worst = Float32(0)
    for i in range(n0):
        var want = Float32(exp(Float64(hx[i]) - Float64(m0)) / s0)
        var err = hd[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 ok (worst ", worst, ") got ", hd[0], hd[1], hd[2])
    if worst > 1e-6:
        print("FAILED")
        return
    # Case 1: large random (odd), [-10, 10]
    var n = 100_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x754075407
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    var nb = ceildiv(n, block_size)
    var dp1 = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    ctx.enqueue_function[max_kernel](da, dp1, Int32(n),
        grid_dim=nb, block_dim=block_size)
    var hp1 = ctx.enqueue_create_host_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=hp1, src_buf=dp1)
    ctx.synchronize()
    mx = hp1[0]
    for i in range(1, nb * block_size):
        if hp1[i] > mx:
            mx = hp1[i]
    var dp2 = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    ctx.enqueue_function[expsum_kernel](da, Float32(mx), dp2, Int32(n),
        grid_dim=nb, block_dim=block_size)
    var hp2 = ctx.enqueue_create_host_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=hp2, src_buf=dp2)
    ctx.synchronize()
    sx = 0.0
    for i in range(nb * block_size):
        sx += Float64(hp2[i])
    var dd = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[norm_kernel](da, Float32(mx), Float32(sx), dd, Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hd2 = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd2, src_buf=dd)
    ctx.synchronize()
    # host reference (full)
    m0 = ha[0]
    for i in range(1, n):
        if ha[i] > m0:
            m0 = ha[i]
    s0 = 0.0
    for i in range(n):
        s0 += exp(Float64(ha[i]) - Float64(m0))
    worst = Float32(0)
    var idx = 0
    var stride = n // 2000 + 1
    while idx < n:
        var want = Float32(exp(Float64(ha[idx]) - Float64(m0)) / s0)
        var err = hd2[idx] - want
        if err < 0: err = -err
        if err > worst: worst = err
        idx += stride
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 1e-6:
        print("FAILED")
        return
    print("softmax mojo: all ok")
