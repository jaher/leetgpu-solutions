# Sparse matrix-vector multiplication (LeetGPU #18) — Modular Mojo GPU
# kernel on the GB10. A arrives as a DENSE M*N row-major buffer (nnz
# informational); y[m] = sum_n A[m*N+n]*x[n]. Mojo 1.2.0, max.gpu API.
# No float atomics/smem on this driver path, and a per-lane partials
# fold for a 1-D result is overkill at M rows — instead each block
# handles one row with 256 lanes striding N, then a SECOND kernel with
# one block per row reduces the per-lane slots (two-kernel partials
# template).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def partial_kernel(a: Pointer[Float32, MutAnyOrigin],
                   x: Pointer[Float32, MutAnyOrigin],
                   part: Pointer[Float32, MutAnyOrigin],
                   n: Int32):
    # one block per row; each lane accumulates its stride into a slot
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Float32 = Float32(0.0)
    var i = lane
    while i < Int(n):
        acc += a.unsafe_offset(row * Int(n) + i)[] * x.unsafe_offset(i)[]
        i += block_size
    part.unsafe_offset(row * block_size + lane)[] = acc


def fold_kernel(part: Pointer[Float32, MutAnyOrigin],
                y: Pointer[Float32, MutAnyOrigin], n: Int32):
    # one block total; each block handles rows strided by grid (M small
    # enough that serial-per-row fold inside one block is fine — but keep
    # parallel: one WARP of lanes folds one row's 256 slots in log steps
    # is unavailable (no smem), so each lane of a 256-block sums a row's
    # slots strided... simplest correct: one thread per ROW, serial 256
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row < Int(n):
        var acc: Float32 = Float32(0.0)
        for l in range(block_size):
            acc += part.unsafe_offset(row * block_size + l)[]
        y.unsafe_offset(row)[] = acc


def run_case[m: Int, n: Int](ctx: DeviceContext, seed: UInt64,
                             sparsify: Bool) raises -> Bool:
    comptime na = m * n
    var ha = ctx.enqueue_create_host_buffer[DType.float32](na)
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(na):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 5.0
    if sparsify:
        var s: UInt64 = seed * 7919
        for i in range(na):
            s = s * 1103515245 + 12345
            if (s >> 16) % 100 < 65:
                ha[i] = Float32(0.0)
    var da = ctx.enqueue_create_buffer[DType.float32](na)
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dpart = ctx.enqueue_create_buffer[DType.float32](m * block_size)
    var dy = ctx.enqueue_create_buffer[DType.float32](m)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[partial_kernel](da, dx, dpart, Int32(n),
        grid_dim=m, block_dim=block_size)
    ctx.enqueue_function[fold_kernel](dpart, dy, Int32(m),
        grid_dim=ceildiv(m, 256), block_dim=256)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](m)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var worst: Float64 = 0.0
    for r in range(m):
        var acc: Float64 = 0.0
        for c in range(n):
            acc += Float64(ha[r * n + c]) * Float64(hx[c])
        var err = Float64(hy[r]) - acc
        if err < 0: err = -err
        if err > worst: worst = err
    print("case ", m, "x", n, " ok (worst ", worst, ")")
    return worst < 1e-3


def main() raises:
    var ctx = DeviceContext()
    if not run_case[3, 4](ctx, 0x1111111, False):
        print("FAILED")
        return
    if not run_case[2, 2](ctx, 0x2222222, False):
        print("FAILED")
        return
    if not run_case[3, 3](ctx, 0x3333333, False):
        print("FAILED")
        return
    if not run_case[2, 3](ctx, 0x4444444, False):
        print("FAILED")
        return
    if not run_case[64, 128](ctx, 0x5555555, True):
        print("FAILED")
        return
    if not run_case[1, 1](ctx, 0x6666666, False):
        print("FAILED")
        return
    if not run_case[1, 7](ctx, 0x7777777, False):
        print("FAILED")
        return
    print("sparse-matrix-vector-multiplication mojo: all ok")
