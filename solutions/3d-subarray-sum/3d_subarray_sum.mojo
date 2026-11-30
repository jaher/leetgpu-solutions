# 3D subarray sum (LeetGPU #49) — Modular Mojo GPU kernel on the GB10.
# sum over input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL], int32 exact;
# layout ((d*m)+r)*k+c. One block per (depth, row) line: 256 lanes stride
# the column window into per-lane Int64 slots (slots indexed by the LINE
# OFFSET pid — the #48 fix), Int64 host fold. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def line_sum_kernel(x: Pointer[Int32, MutAnyOrigin],
                    part: Pointer[Int64, MutAnyOrigin],
                    m: Int32, k: Int32, sd: Int32, sr: Int32,
                    sc: Int32, ec: Int32, nrows: Int32):
    # one block per (depth, row) line; block_idx.x = d_off*nrows + r_off
    var pid = Int(block_idx.x)
    var d = Int(sd) + pid // Int(nrows)
    var r = Int(sr) + pid % Int(nrows)
    var lane = Int(thread_idx.x)
    var acc: Int64 = 0
    var i = Int(sc) + lane
    var last = Int(ec)
    while i <= last:
        acc += Int64(x.unsafe_offset((d * Int(m) + r) * Int(k) + i)[])
        i += block_size
    part.unsafe_offset(pid * block_size + lane)[] = acc


def run_case[n: Int, m: Int, k: Int](ctx: DeviceContext, seed: UInt64,
        sd: Int, ed: Int, sr: Int, er: Int, sc: Int, ec: Int,
        lo: Int, hi: Int) raises -> Bool:
    comptime total = n * m * k
    var hx = ctx.enqueue_create_host_buffer[DType.int32](total)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(total):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Int32(lo + Int((rng_state >> 33) % UInt64(hi - lo)))
    var ndepth = ed - sd + 1
    var nrows = er - sr + 1
    var lines = ndepth * nrows
    var dx = ctx.enqueue_create_buffer[DType.int32](total)
    var dpart = ctx.enqueue_create_buffer[DType.int64](lines * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[line_sum_kernel](dx, dpart, Int32(m), Int32(k),
        Int32(sd), Int32(sr), Int32(sc), Int32(ec), Int32(nrows),
        grid_dim=lines, block_dim=block_size)
    var hpart = ctx.enqueue_create_host_buffer[DType.int64](lines * block_size)
    ctx.enqueue_copy(dst_buf=hpart, src_buf=dpart)
    ctx.synchronize()
    var got: Int64 = 0
    for i in range(lines * block_size):
        got += Int64(hpart[i])
    var want_cnt: Int64 = 0
    for d in range(sd, ed + 1):
        for r in range(sr, er + 1):
            for c in range(sc, ec + 1):
                want_cnt += Int64(hx[(d * m + r) * k + c])
    var ok = got == want_cnt
    if ok:
        print("case ", n, "x", m, "x", k, " d[", sd, ",", ed, "] r[", sr,
              ",", er, "] c[", sc, ",", ec, "] got ", got, " ok")
    else:
        print("case ", n, "x", m, "x", k, " got ", got, " want ", want_cnt,
              " FAIL")
    return ok


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 2](ctx, 0x1111111, 0, 1, 0, 1, 0, 1, 1, 9):
        print("FAILED")
        return
    if not run_case[2, 2, 2](ctx, 0x2222222, 1, 1, 0, 1, 0, 1, 1, 9):
        print("FAILED")
        return
    if not run_case[64, 64, 64](ctx, 0x3333333, 5, 60, 10, 50, 3, 55, -5, 6):
        print("FAILED")
        return
    if not run_case[500, 500, 500](ctx, 0x4444444, 11, 498, 0, 499, 0, 499,
                                   1, 12):
        print("FAILED")
        return
    print("3d-subarray-sum mojo: all ok")
