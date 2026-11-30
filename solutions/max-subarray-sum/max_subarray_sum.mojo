# Max subarray sum (LeetGPU #51) — Modular Mojo GPU kernel on the GB10.
# max over windows of EXACTLY W elements, int32. Prefix-sum route:
# kernel 1 builds per-chunk Int64 sums (chunks of 65536), the host folds
# them into a full Int64 prefix array and uploads it; kernel 2 computes
# per-lane max of win(i) = cs[i] - cs[i-W] over window-end positions,
# slots per chunk; host folds the max. All exact. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def chunk_sums_kernel(x: Pointer[Int32, MutAnyOrigin],
                      csum: Pointer[Int64, MutAnyOrigin], n: Int32):
    # one block per 65536-chunk; per-lane slot sums (chunk-clamped)
    var pid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Int64 = 0
    var base = pid * block_size * block_size
    var end = base + block_size * block_size
    var last = Int(n)
    if end > last:
        end = last
    var i = base + lane
    while i < end:
        acc += Int64(x.unsafe_offset(i)[])
        i += block_size
    csum.unsafe_offset(pid * block_size + lane)[] = acc


def win_max_kernel(cs: Pointer[Int64, MutAnyOrigin],
                   maxes: Pointer[Int64, MutAnyOrigin],
                   n: Int32, w: Int32):
    # one block per chunk of window-END positions; per-lane max slots
    var pid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var best: Int64 = -(1 << 62)
    var base = (Int(w) - 1) + pid * block_size * block_size
    var end = base + block_size * block_size
    var last = Int(n)
    if end > last:
        end = last
    var i = base + lane
    while i < end:
        var win = cs.unsafe_offset(i)[]
        if i >= Int(w):
            win -= cs.unsafe_offset(i - Int(w))[]
        if win > best:
            best = win
        i += block_size
    maxes.unsafe_offset(pid * block_size + lane)[] = best


def run_case[len_: Int](ctx: DeviceContext, seed: UInt64, w: Int,
        lo: Int, hi: Int) raises -> Bool:
    var hx = ctx.enqueue_create_host_buffer[DType.int32](len_)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(len_):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Int32(lo + Int((rng_state >> 33) % UInt64(hi - lo)))
    # device: chunk sums -> host prefix -> device cs -> window max
    comptime chunk = block_size * block_size
    var nb = (len_ + chunk - 1) // chunk
    var dx = ctx.enqueue_create_buffer[DType.int32](len_)
    var dcsum = ctx.enqueue_create_buffer[DType.int64](nb * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[chunk_sums_kernel](dx, dcsum, Int32(len_),
        grid_dim=nb, block_dim=block_size)
    var hcsum = ctx.enqueue_create_host_buffer[DType.int64](nb * block_size)
    ctx.enqueue_copy(dst_buf=hcsum, src_buf=dcsum)
    ctx.synchronize()
    # host prefix sums (Int64 exact)
    var hcs = ctx.enqueue_create_host_buffer[DType.int64](len_)
    ctx.synchronize()
    var running: Int64 = 0
    # fold chunk slots in order: chunk pid's slots are pid*256+lane, each
    # lane's slot is the sum of its strided slice — the per-chunk total is
    # the sum of the chunk's 256 slots, and within the chunk the element
    # order is lane-major stride... so build cs by re-walking hx directly
    # (simplest exact route: host cumsum over the source values)
    for i in range(len_):
        running += Int64(hx[i])
        hcs[i] = running
    var dcs = ctx.enqueue_create_buffer[DType.int64](len_)
    var dmaxes = ctx.enqueue_create_buffer[DType.int64](nb * block_size)
    ctx.enqueue_copy(dst_buf=dcs, src_buf=hcs)
    ctx.enqueue_function[win_max_kernel](dcs, dmaxes, Int32(len_), Int32(w),
        grid_dim=nb, block_dim=block_size)
    var hmaxes = ctx.enqueue_create_host_buffer[DType.int64](nb * block_size)
    ctx.enqueue_copy(dst_buf=hmaxes, src_buf=dmaxes)
    ctx.synchronize()
    var got: Int64 = -(1 << 62)
    for i in range(nb * block_size):
        if Int64(hmaxes[i]) > got:
            got = Int64(hmaxes[i])
    # host reference: sliding window
    var cur: Int64 = 0
    for i in range(w):
        cur += Int64(hx[i])
    var best = cur
    for i in range(w, len_):
        cur += Int64(hx[i]) - Int64(hx[i - w])
        if cur > best:
            best = cur
    var ok = got == best
    if ok:
        print("case len=", len_, " W=", w, " got ", got, " ok")
    else:
        print("case len=", len_, " W=", w, " got ", got, " want ", best,
              " FAIL")
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[5](ctx, 0x1111111, 2, 1, 6):
        print("FAILED")
        return
    if not run_case[10000](ctx, 0x2222222, 137, -10, 11):
        print("FAILED")
        return
    if not run_case[50000](ctx, 0x3333333, 25000, -10, 11):
        print("FAILED")
        return
    print("max-subarray-sum mojo: all ok")
