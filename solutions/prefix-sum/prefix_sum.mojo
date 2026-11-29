# Prefix sum (LeetGPU #16) — Modular Mojo GPU kernels on the GB10.
# Inclusive scan of N fp32 values. Mojo 1.2.0, max.gpu API.
# No smem/atomics in this driver path (and a scan is inherently
# cross-lane), so: kernel 1 = one thread PER BLOCK serially scans its
# chunk and also writes the block total; HOST scans the nb totals
# (nb <= 62 at 250k — trivial) and feeds the offsets to kernel 2, which
# adds them elementwise in parallel.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime chunk = 4096


def scan_kernel(x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                totals: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if lane == 0:
        var start = bid * chunk
        var end = start + chunk
        if end > Int(n):
            end = Int(n)
        var acc: Float32 = Float32(0.0)
        var i = start
        while i < end:
            acc += x.unsafe_offset(i)[]
            dst.unsafe_offset(i)[] = acc
            i += 1
        totals.unsafe_offset(bid)[] = acc


def add_offsets_kernel(dst: Pointer[Float32, MutAnyOrigin],
                       offs: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * chunk
    var end = start + chunk
    if end > Int(n):
        end = Int(n)
    var off = offs.unsafe_offset(bid)[]
    var i = start + lane
    while i < end:
        dst.unsafe_offset(i)[] += off
        i += Int(block_dim.x)


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,2,3,4] -> [1,3,6,10]
    comptime n0 = 4
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.0)
    var nb0 = ceildiv(n0, chunk)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dd = ctx.enqueue_create_buffer[DType.float32](n0)
    var dt = ctx.enqueue_create_buffer[DType.float32](nb0)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[scan_kernel](dx, dd, dt, Int32(n0),
        grid_dim=nb0, block_dim=1)
    var ht = ctx.enqueue_create_host_buffer[DType.float32](nb0)
    ctx.enqueue_copy(dst_buf=ht, src_buf=dt)
    ctx.synchronize()
    # host scan of block totals -> exclusive offsets
    var hoffs = ctx.enqueue_create_host_buffer[DType.float32](nb0)
    ctx.synchronize()
    var acc: Float64 = 0.0
    for b in range(nb0):
        hoffs[b] = Float32(acc)
        acc += Float64(ht[b])
    var dof = ctx.enqueue_create_buffer[DType.float32](nb0)
    ctx.enqueue_copy(dst_buf=dof, src_buf=hoffs)
    ctx.enqueue_function[add_offsets_kernel](dd, dof, Int32(n0),
        grid_dim=nb0, block_dim=256)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    comptime want0 = (1.0, 3.0, 6.0, 10.0)
    var worst = Float32(0)
    comptime for i in range(n0):
        comptime w = want0[i]
        var err = hd[i] - Float32(w)
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    # Case 1: large random (odd), [-100, 100]
    var n = 1_000_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x954095409
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 10.0 - 100.0
    var nb = ceildiv(n, chunk)
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var ddb = ctx.enqueue_create_buffer[DType.float32](n)
    var dtt = ctx.enqueue_create_buffer[DType.float32](nb)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[scan_kernel](da, ddb, dtt, Int32(n),
        grid_dim=nb, block_dim=1)
    var htt = ctx.enqueue_create_host_buffer[DType.float32](nb)
    ctx.enqueue_copy(dst_buf=htt, src_buf=dtt)
    ctx.synchronize()
    var hof2 = ctx.enqueue_create_host_buffer[DType.float32](nb)
    ctx.synchronize()
    acc = 0.0
    for b in range(nb):
        hof2[b] = Float32(acc)
        acc += Float64(htt[b])
    var dof2 = ctx.enqueue_create_buffer[DType.float32](nb)
    ctx.enqueue_copy(dst_buf=dof2, src_buf=hof2)
    ctx.enqueue_function[add_offsets_kernel](ddb, dof2, Int32(n),
        grid_dim=nb, block_dim=256)
    var hd2 = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hd2, src_buf=ddb)
    ctx.synchronize()
    # host reference on a subsample
    worst = Float32(0)
    var idx = 0
    var stride = n // 2000 + 1
    var run: Float64 = 0.0
    var next_check = 0
    for i in range(n):
        run += Float64(ha[i])
        if i == next_check:
            # allclose-style with the UPSTREAM tolerance (atol=rtol=0.01 —
            # fp32 running sums over 1M terms drift ~1e-3 vs fp64; the loose
            # gate is deliberate, matching the challenge's own tolerance)
            var err = hd2[i] - Float32(run)
            if err < 0: err = -err
            var lim = Float32(0.01) + Float32(0.01) * Float32(abs(run))
            if err > lim:
                worst = err
            next_check += stride
    print("case 1 n=", n, " ok (worst violation ", worst, ")")
    if worst > 0:
        print("FAILED")
        return
    print("prefix-sum mojo: all ok")
