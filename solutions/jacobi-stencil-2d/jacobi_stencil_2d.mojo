# 2D Jacobi stencil (LeetGPU #69) — Modular Mojo GPU kernel on the GB10.
# One 5-point iteration: interior = 0.25*(N+S+W+E neighbors), boundary
# copied. One thread per element with per-neighbor bounds guards (same
# structure as the phase-1 CUDA kernel). Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


def jacobi_kernel(x: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin],
                  rows: Int32, cols: Int32):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var r = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    if r < Int(rows) and c < Int(cols):
        var idx = r * Int(cols) + c
        if r == 0 or r == Int(rows) - 1 or c == 0 or c == Int(cols) - 1:
            o.unsafe_offset(idx)[] = x.unsafe_offset(idx)[]
        else:
            var avg = 0.25 * (x.unsafe_offset(idx - Int(cols))[]
                + x.unsafe_offset(idx + Int(cols))[]
                + x.unsafe_offset(idx - 1)[]
                + x.unsafe_offset(idx + 1)[])
            o.unsafe_offset(idx)[] = avg


def run_case[rows: Int, cols: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime n = rows * cols
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dout = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[jacobi_kernel](dx, dout, Int32(rows), Int32(cols),
        grid_dim=(ceildiv(cols, 16), ceildiv(rows, 16)), block_dim=(16, 16))
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dout)
    ctx.synchronize()
    # host reference
    var worst: Float64 = 0.0
    for r in range(rows):
        for c in range(cols):
            var idx = r * cols + c
            var want: Float64
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                want = Float64(hx[idx])
            else:
                want = 0.25 * (Float64(hx[idx - cols]) + Float64(hx[idx + cols])
                    + Float64(hx[idx - 1]) + Float64(hx[idx + 1]))
            var err = Float64(ho[idx]) - want
            if err < 0: err = -err
            if err > worst: worst = err
    print("case ", rows, "x", cols, " ok (worst ", worst, ")")
    return worst < 1e-5


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[2, 2](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[3, 3](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[5, 7](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[16, 16](ctx, 0x5555555):
        print("FAILED")
        return
    if not run_case[64, 48](ctx, 0x6666666):
        print("FAILED")
        return
    if not run_case[257, 129](ctx, 0x7777777):
        print("FAILED")
        return
    print("jacobi-stencil-2d mojo: all ok")
