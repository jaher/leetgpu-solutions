# Stream compaction (LeetGPU #72) — Modular Mojo GPU kernel on the GB10.
# keep A[i] > 0, order-preserving, into out (pre-zeroed). Two-kernel
# prefix-rank scheme: kernel 1 computes per-block inclusive mask scans +
# block totals (thread 0 serial per block, fp-exact int32); host folds
# block offsets; kernel 2 scatters positives to out[incl - mask + off].
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def scan_kernel(a: Pointer[Float32, MutAnyOrigin],
                incl: Pointer[Int32, MutAnyOrigin],
                btot: Pointer[Int32, MutAnyOrigin],
                n: Int32):
    # one block per chunk; thread 0 serial inclusive mask scan
    var pid = Int(block_idx.x)
    var base = pid * Int(block_size)
    if Int(thread_idx.x) == 0:
        var run: Int32 = 0
        var end = base + Int(block_size)
        var last = Int(n)
        if end > last:
            end = last
        for i in range(base, end):
            if a.unsafe_offset(i)[] > 0.0:
                run += 1
            incl.unsafe_offset(i)[] = run
        btot.unsafe_offset(pid)[] = run


def scatter_kernel(a: Pointer[Float32, MutAnyOrigin],
                   incl: Pointer[Int32, MutAnyOrigin],
                   boff: Pointer[Int32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   n: Int32):
    # per element: rank = incl[i] - mask[i] + block offset; positives only
    var pid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var base = pid * Int(block_size)
    var end = base + Int(block_size)
    var last = Int(n)
    if end > last:
        end = last
    var off = boff.unsafe_offset(pid)[]
    var i = base + lane
    while i < end:
        if a.unsafe_offset(i)[] > 0.0:
            var rank = incl.unsafe_offset(i)[] - 1 + off
            o.unsafe_offset(rank)[] = a.unsafe_offset(i)[]
        i += block_size


def run_case[n: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    comptime nb = ceildiv(n, block_size)
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dincl = ctx.enqueue_create_buffer[DType.int32](n)
    var dbtot = ctx.enqueue_create_buffer[DType.int32](nb)
    var dboff = ctx.enqueue_create_buffer[DType.int32](nb)
    var dout = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[scan_kernel](da, dincl, dbtot, Int32(n),
        grid_dim=nb, block_dim=block_size)
    var hbtot = ctx.enqueue_create_host_buffer[DType.int32](nb)
    var hboff = ctx.enqueue_create_host_buffer[DType.int32](nb)
    ctx.enqueue_copy(dst_buf=hbtot, src_buf=dbtot)
    ctx.synchronize()
    # exclusive block offsets
    hboff[0] = 0
    for b in range(1, nb):
        hboff[b] = hboff[b - 1] + hbtot[b - 1]
    ctx.enqueue_copy(dst_buf=dboff, src_buf=hboff)
    ctx.enqueue_function[scatter_kernel](da, dincl, dboff, dout, Int32(n),
        grid_dim=nb, block_dim=block_size)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # host reference
    var bad = 0
    var k: Int64 = 0
    for i in range(n):
        if Float64(ha[i]) > 0.0:
            if Float64(ho[Int(k)]) != Float64(ha[i]):
                bad += 1
            k += 1
    # tail must stay zero
    var kk = Int(k)
    for i in range(kk, n):
        if Float64(ho[i]) != 0.0:
            bad += 1
    print("case n=", n, " kept=", k, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[2](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[5](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[100000](ctx, 0x5555555):
        print("FAILED")
        return
    print("stream-compaction mojo: all ok")
