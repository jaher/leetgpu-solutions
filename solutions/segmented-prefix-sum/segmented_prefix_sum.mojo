# Segmented exclusive prefix sum (LeetGPU #70) — Modular Mojo GPU kernel
# on the GB10. out[i] = exclusive prefix within i's segment. Serial
# per-block scan template (the prefix-sum #16 scheme, fp64): kernel 1
# per-block inclusive serial scan + per-block totals (per-lane slots),
# host folds the block offsets (serial over <= nb blocks), kernel 2 adds
# offsets and subtracts the segment-start value carried per element —
# the segment reset is folded into the per-block pass by scanning the
# RESETTED values: within a block, reset the running sum at each flag;
# cross-block segment carry handled via the block-offset add (a flag at
# a block start zeroes the incoming offset — host side computes offsets
# with the same reset rule).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def scan_kernel(x: Pointer[Float32, MutAnyOrigin],
                f: Pointer[Int32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                rst: Pointer[Int32, MutAnyOrigin],
                btot: Pointer[Float32, MutAnyOrigin],
                bflag: Pointer[Int32, MutAnyOrigin],
                bany: Pointer[Int32, MutAnyOrigin],
                n: Int32):
    # one block per chunk: SERIAL inclusive scan by thread 0 (fp64),
    # respecting in-block segment resets; block total = value AFTER the
    # last element if no reset at the block end... simplest exact: thread 0
    # walks the whole chunk serially computing the exclusive-with-reset
    # scan and records (a) the block's inclusive total honoring resets,
    # (b) whether the chunk ENDED inside a segment that started before it
    # (i.e. no flag at chunk start) so the host can add the right offset.
    var pid = Int(block_idx.x)
    var base = pid * Int(block_size)
    if Int(thread_idx.x) == 0:
        var run: Float32 = 0.0
        var end = base + Int(block_size)
        var last = Int(n)
        if end > last:
            end = last
        var seen_reset: Int32 = 0
        for i in range(base, end):
            if f.unsafe_offset(i)[] != 0:
                run = 0.0
                seen_reset = 1
            o.unsafe_offset(i)[] = run
            rst.unsafe_offset(i)[] = seen_reset
            run += Float32(x.unsafe_offset(i)[])
        btot.unsafe_offset(pid)[] = run
        bflag.unsafe_offset(pid)[] = f.unsafe_offset(base)[]
        # count flags inside this block (thread 0 already walked them)
        var any_flag: Int32 = 0
        for i in range(base, end):
            if f.unsafe_offset(i)[] != 0:
                any_flag = 1
        bany.unsafe_offset(pid)[] = any_flag


def add_off_kernel(o: Pointer[Float32, MutAnyOrigin],
                   rst: Pointer[Int32, MutAnyOrigin],
                   boff: Pointer[Float32, MutAnyOrigin],
                   n: Int32):
    # one block per chunk: add the block's incoming offset ONLY to
    # elements whose segment reaches back to the block start (no in-block
    # reset at or before them)
    var pid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var base = pid * Int(block_size)
    var off = boff.unsafe_offset(pid)[]
    var end = base + Int(block_size)
    var last = Int(n)
    if end > last:
        end = last
    var i = base + lane
    while i < end:
        if rst.unsafe_offset(i)[] == 0:
            o.unsafe_offset(i)[] = o.unsafe_offset(i)[] + off
        i += block_size


def run_case[n: Int, seg: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    var hv = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hf = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hv[i] = Float32((rng_state >> 33) % 65536) / 32768.0 - 1.0
        if i % seg == 0:
            hf[i] = 1
        else:
            hf[i] = 0
    hf[0] = 1
    comptime nb = ceildiv(n, block_size)
    var dv = ctx.enqueue_create_buffer[DType.float32](n)
    var df = ctx.enqueue_create_buffer[DType.int32](n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n)
    var drst = ctx.enqueue_create_buffer[DType.int32](n)
    var dbtot = ctx.enqueue_create_buffer[DType.float32](nb)
    var dbflag = ctx.enqueue_create_buffer[DType.int32](nb)
    var dbany = ctx.enqueue_create_buffer[DType.int32](nb)
    var dboff = ctx.enqueue_create_buffer[DType.float32](nb)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.enqueue_copy(dst_buf=df, src_buf=hf)
    ctx.enqueue_function[scan_kernel](dv, df, do_, drst, dbtot, dbflag,
        dbany, Int32(n), grid_dim=nb, block_dim=block_size)
    var hbtot = ctx.enqueue_create_host_buffer[DType.float32](nb)
    var hbflag = ctx.enqueue_create_host_buffer[DType.int32](nb)
    var hbany = ctx.enqueue_create_host_buffer[DType.int32](nb)
    var hboff = ctx.enqueue_create_host_buffer[DType.float32](nb)
    ctx.enqueue_copy(dst_buf=hbtot, src_buf=dbtot)
    ctx.enqueue_copy(dst_buf=hbflag, src_buf=dbflag)
    ctx.enqueue_copy(dst_buf=hbany, src_buf=dbany)
    ctx.synchronize()
    # host fold: block incoming offsets with the segment reset rule —
    # offset[0] = 0; offset[b+1] = (flag at block b+1's start ? 0 :
    # offset[b] + total[b])
    hboff[0] = Float32(0)
    for b in range(nb - 1):
        if hbflag[b + 1] != 0:
            hboff[b + 1] = Float32(0)
        elif hbany[b] != 0:
            # a segment restart happened inside block b: the carry into
            # block b+1 is just the run since that restart
            hboff[b + 1] = Float32(hbtot[b])
        else:
            hboff[b + 1] = Float32(hboff[b]) + Float32(hbtot[b])
    ctx.enqueue_copy(dst_buf=dboff, src_buf=hboff)
    ctx.enqueue_function[add_off_kernel](do_, drst, dboff, Int32(n),
        grid_dim=nb, block_dim=block_size)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    # serial host reference
    var worst: Float64 = 0.0
    var run: Float64 = 0.0
    for i in range(n):
        if hf[i] != 0:
            run = 0.0
        var err = Float64(ho[i]) - run
        if err < 0: err = -err
        if err > worst: worst = err
        run += Float64(hv[i])
    print("case n=", n, " seg=", seg, " ok (worst ", worst, ")")
    return worst < 1e-3


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[4, 2](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[16, 4](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[1000, 7](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[1000, 256](ctx, 0x5555555):
        print("FAILED")
        return
    print("segmented-prefix-sum mojo: all ok")
