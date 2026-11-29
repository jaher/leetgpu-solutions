# Count 2D array element (LeetGPU #44) — Modular Mojo GPU kernel on the
# GB10. count of input[i] == K over N x M int32. Per-lane slot counts +
# host fp64 fold (no atomics on this driver path). Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def lane_count_kernel(x: Pointer[Int32, MutAnyOrigin],
                      part: Pointer[Int32, MutAnyOrigin],
                      total: Int32, k: Int32):
    var pid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Int32 = 0
    var base = pid * block_size * block_size
    var end = base + block_size * block_size
    var last = Int(total)
    if end > last:
        end = last
    var i = base + lane
    while i < end:
        if x.unsafe_offset(i)[] == k:
            acc += 1
        i += block_size
    part.unsafe_offset(pid * block_size + lane)[] = acc


def run_case[rows: Int, cols: Int](ctx: DeviceContext, seed: UInt64,
        k: Int, lo: Int, hi: Int) raises -> Bool:
    comptime total = rows * cols
    comptime nb = ceildiv(total, block_size * block_size)
    var hx = ctx.enqueue_create_host_buffer[DType.int32](total)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(total):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Int32(lo + Int((rng_state >> 33) % UInt64(hi - lo)))
    var dx = ctx.enqueue_create_buffer[DType.int32](total)
    var dpart = ctx.enqueue_create_buffer[DType.int32](nb * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[lane_count_kernel](dx, dpart, Int32(total), Int32(k),
        grid_dim=nb, block_dim=block_size)
    var hpart = ctx.enqueue_create_host_buffer[DType.int32](nb * block_size)
    ctx.enqueue_copy(dst_buf=hpart, src_buf=dpart)
    ctx.synchronize()
    var got: Int64 = 0
    for i in range(nb * block_size):
        got += Int64(hpart[i])
    var want_cnt: Int64 = 0
    for i in range(total):
        if Int(hx[i]) == k:
            want_cnt += 1
    var ok = got == want_cnt
    if ok:
        print("case ", rows, "x", cols, " K=", k, " got ", got, " want ", want_cnt, " ok")
    else:
        print("case ", rows, "x", cols, " K=", k, " got ", got, " want ", want_cnt, " FAIL")
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2](ctx, 0x1111111, 2, 1, 4):
        print("FAILED")
        return
    if not run_case[3, 1](ctx, 0x2222222, 7, 7, 8):
        print("FAILED")
        return
    if not run_case[1, 5](ctx, 0x3333333, 1, 0, 2):
        print("FAILED")
        return
    if not run_case[512, 512](ctx, 0x4444444, 2, 1, 4):
        print("FAILED")
        return
    if not run_case[10000, 10000](ctx, 0x5555555, 1, 1, 3):
        print("FAILED")
        return
    print("count-2d-array-element mojo: all ok")
