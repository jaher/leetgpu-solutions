# 2D subarray sum (LeetGPU #48) — Modular Mojo GPU kernel on the GB10.
# sum input[S_ROW..E_ROW][S_COL..E_COL], int32 exact. One block per
# window row: 256 lanes stride the row's column window (int32 slots),
# Int64 host fold over the row partials. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def row_sum_kernel(x: Pointer[Int32, MutAnyOrigin],
                   part: Pointer[Int64, MutAnyOrigin],
                   m: Int32, sr: Int32, sc: Int32, ec: Int32):
    # one block per window row; block_idx.x = row offset from S_ROW; per-lane
    # slots (every lane writes its own slot — the host folds)
    var row = Int(sr) + Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Int64 = 0
    var i = Int(sc) + lane
    var last = Int(ec)
    while i <= last:
        acc += Int64(x.unsafe_offset(row * Int(m) + i)[])
        i += block_size
    part.unsafe_offset(Int(block_idx.x) * block_size + lane)[] = acc


def run_case[n: Int, m: Int](ctx: DeviceContext, seed: UInt64,
        sr: Int, er: Int, sc: Int, ec: Int, lo: Int, hi: Int) raises -> Bool:
    comptime total = n * m
    var hx = ctx.enqueue_create_host_buffer[DType.int32](total)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(total):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Int32(lo + Int((rng_state >> 33) % UInt64(hi - lo)))
    var nrows = er - sr + 1
    var dx = ctx.enqueue_create_buffer[DType.int32](total)
    var dpart = ctx.enqueue_create_buffer[DType.int64](nrows * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[row_sum_kernel](dx, dpart, Int32(m), Int32(sr),
        Int32(sc), Int32(ec), grid_dim=nrows, block_dim=block_size)
    var hpart = ctx.enqueue_create_host_buffer[DType.int64](nrows * block_size)
    ctx.enqueue_copy(dst_buf=hpart, src_buf=dpart)
    ctx.synchronize()
    var got: Int64 = 0
    for r in range(nrows * block_size):
        got += Int64(hpart[r])
    var want_cnt: Int64 = 0
    for r in range(sr, er + 1):
        for c in range(sc, ec + 1):
            want_cnt += Int64(hx[r * m + c])
    var ok = got == want_cnt
    if ok:
        print("case ", n, "x", m, " rows[", sr, ",", er, "] cols[", sc, ",",
              ec, "] got ", got, " ok")
    else:
        print("case ", n, "x", m, " rows[", sr, ",", er, "] cols[", sc, ",",
              ec, "] got ", got, " want ", want_cnt, " FAIL")
    return ok


def main() raises:
    var ctx = DeviceContext()
    # fixed shape 3x3 rows[0,1] cols[1,2] with random values; the host
    # loop below is the reference.
    if not run_case[3, 3](ctx, 0x1111111, 0, 1, 1, 2, 1, 10):
        print("FAILED")
        return
    if not run_case[512, 512](ctx, 0x2222222, 10, 500, 20, 400, -5, 6):
        print("FAILED")
        return
    if not run_case[10000, 10000](ctx, 0x3333333, 0, 9998, 1, 9999, 1, 12):
        print("FAILED")
        return
    print("2d-subarray-sum mojo: all ok")
