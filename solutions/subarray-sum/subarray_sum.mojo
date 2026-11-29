# Subarray sum (LeetGPU #47) — Modular Mojo GPU kernel on the GB10.
# output[0] = sum input[S..E] inclusive, int32 exact. Chunk-clamped lane
# sums over the [S, E] window + Int64 host fold (the #44/#45 scheme).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def lane_sum_kernel(x: Pointer[Int32, MutAnyOrigin],
                    part: Pointer[Int32, MutAnyOrigin],
                    s: Int32, e: Int32):
    # block pid owns window chunk [s + pid*chunk, min(+chunk, e+1))
    var pid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Int32 = 0
    var base = Int(s) + pid * block_size * block_size
    var end = base + block_size * block_size
    var last = Int(e) + 1
    if end > last:
        end = last
    var i = base + lane
    while i < end:
        acc += x.unsafe_offset(i)[]
        i += block_size
    part.unsafe_offset(pid * block_size + lane)[] = acc


def run_case[len_: Int](ctx: DeviceContext, seed: UInt64, s: Int, e: Int,
        lo: Int, hi: Int) raises -> Bool:
    var hx = ctx.enqueue_create_host_buffer[DType.int32](len_)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(len_):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Int32(lo + Int((rng_state >> 33) % UInt64(hi - lo)))
    comptime chunk = block_size * block_size
    var nb = (e - s + 1 + chunk - 1) // chunk
    var dx = ctx.enqueue_create_buffer[DType.int32](len_)
    var dpart = ctx.enqueue_create_buffer[DType.int32](nb * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[lane_sum_kernel](dx, dpart, Int32(s), Int32(e),
        grid_dim=nb, block_dim=block_size)
    var hpart = ctx.enqueue_create_host_buffer[DType.int32](nb * block_size)
    ctx.enqueue_copy(dst_buf=hpart, src_buf=dpart)
    ctx.synchronize()
    var got: Int64 = 0
    for i in range(nb * block_size):
        got += Int64(hpart[i])
    var want_cnt: Int64 = 0
    for i in range(s, e + 1):
        want_cnt += Int64(hx[i])
    var ok = got == want_cnt
    if ok:
        print("case len=", len_, " [", s, ",", e, "] got ", got, " ok")
    else:
        print("case len=", len_, " [", s, ",", e, "] got ", got, " want ",
              want_cnt, " FAIL")
    return ok


def main() raises:
    var ctx = DeviceContext()
    # fixed small cases: hand-set values
    var h1 = ctx.enqueue_create_host_buffer[DType.int32](5)
    ctx.synchronize()
    h1[0] = 1
    h1[1] = 2
    h1[2] = 3
    h1[3] = 4
    h1[4] = 5
    var d1 = ctx.enqueue_create_buffer[DType.int32](5)
    var p1 = ctx.enqueue_create_buffer[DType.int32](block_size)
    ctx.enqueue_copy(dst_buf=d1, src_buf=h1)
    ctx.enqueue_function[lane_sum_kernel](d1, p1, Int32(1), Int32(3),
        grid_dim=1, block_dim=block_size)
    var hp1 = ctx.enqueue_create_host_buffer[DType.int32](block_size)
    ctx.enqueue_copy(dst_buf=hp1, src_buf=p1)
    ctx.synchronize()
    var got: Int64 = 0
    for i in range(block_size):
        got += Int64(hp1[i])
    var ok = got == 9
    if ok:
        print("case [1,3] of [1..5] got ", got, " ok")
    else:
        print("case [1,3] of [1..5] got ", got, " want 9 FAIL")
    if not ok:
        print("FAILED")
        return
    if not run_case[1_000_000](ctx, 0x2222222, 1000, 999_000, -5, 6):
        print("FAILED")
        return
    if not run_case[100_000_000](ctx, 0x3333333, 17651, 98_765_431, 1, 12):
        print("FAILED")
        return
    print("subarray-sum mojo: all ok")
