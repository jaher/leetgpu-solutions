# Hadamard Transform (LeetGPU #103) — Modular Mojo GPU kernel on the
# GB10. One THREAD per row: scalar fp64 in-place butterfly stages
# (h = 1, 2, ..., N/2; pair (j, j+h) -> (a+b, a-b)) then / sqrt(N).
# Rows run in parallel; no atomics (one owner per row). Mojo 1.2.0,
# max.gpu.
from std.math import ceildiv, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def hadamard_kernel(x: Pointer[Float32, MutAnyOrigin],
                    o: Pointer[Float32, MutAnyOrigin],
                    N: Int32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    # copy row into the output, transform in place there
    var base = row * Int(N)
    var j: Int = 0
    while j < Int(N):
        o.unsafe_offset(base + j)[] = x.unsafe_offset(base + j)[]
        j += 1
    var h: Int = 1
    while h < Int(N):
        var blk: Int = 0
        while blk < Int(N):
            j = 0
            while j < h:
                var a = Float64(o.unsafe_offset(base + blk + j)[])
                var b = Float64(o.unsafe_offset(base + blk + j + h)[])
                o.unsafe_offset(base + blk + j)[] = Float32(a + b)
                o.unsafe_offset(base + blk + j + h)[] = Float32(a - b)
                j += 1
            blk += 2 * h
        h *= 2
    var scale = 1.0 / sqrt(Float64(N))
    j = 0
    while j < Int(N):
        o.unsafe_offset(base + j)[] = Float32(Float64(o.unsafe_offset(base + j)[]) * scale)
        j += 1


def run_case[B: Int, N: Int](ctx: DeviceContext, seed: UInt64,
        mode: Int) raises -> Bool:
    # mode 0: single row [1.5], mode 1: [1, -1], mode 2: statement rows,
    # mode 3: LCG random
    comptime n = B * N
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    if mode == 0:
        hx[0] = 1.5
        if B > 1:
            hx[1] = -2.0
        if B > 2:
            hx[2] = 0.0
    elif mode == 1:
        hx[0] = 1.0
        hx[1] = -1.0
    elif mode == 2:
        # B=2, N=4: statement example rows
        hx[0] = 1.0
        hx[1] = 2.0
        hx[2] = 3.0
        hx[3] = 4.0
        hx[4] = -1.0
        hx[5] = 0.5
        hx[6] = -0.5
        hx[7] = 1.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    for i in range(n):
        href[i] = Float64(hx[i])
    for b in range(B):
        var base = b * N
        var h: Int = 1
        while h < N:
            var blk: Int = 0
            while blk < N:
                var j: Int = 0
                while j < h:
                    var a = href[base + blk + j]
                    var b2 = href[base + blk + j + h]
                    href[base + blk + j] = a + b2
                    href[base + blk + j + h] = a - b2
                    j += 1
                blk += 2 * h
            h *= 2
        var scale = 1.0 / sqrt(Float64(N))
        for j in range(N):
            href[base + j] = href[base + j] * scale
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.synchronize()
    ctx.enqueue_function[hadamard_kernel](dx, do_, Int32(N), grid_dim=B,
        block_dim=1)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-5 + 1e-5 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", B, " N=", N, " mode=", mode, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[3, 1](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 2](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[2, 4](ctx, 0, 2):
        print("FAILED")
        return
    if not run_case[4, 16](ctx, 0x1111111, 3):
        print("FAILED")
        return
    if not run_case[8, 32](ctx, 0x2222222, 3):
        print("FAILED")
        return
    if not run_case[4, 256](ctx, 0x3333333, 3):
        print("FAILED")
        return
    if not run_case[16, 1024](ctx, 0x4444444, 3):
        print("FAILED")
        return
    print("hadamard-transform mojo: all ok")
