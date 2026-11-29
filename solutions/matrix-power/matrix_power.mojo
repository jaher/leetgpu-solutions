# Matrix power (LeetGPU #37) — Modular Mojo GPU kernel on the GB10.
# output = input^P, N x N fp32, P >= 1. Binary exponentiation with
# repeated GEMMs; each GEMM is a one-thread-per-output-cell kernel (fp32
# MAC over K — the row-argmax/conv pattern; the verification sizes are
# N<=64 so the O(N^3) scalar kernel is microseconds). Mojo 1.2.0, max.gpu.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def matmul_kernel(a: Pointer[Float32, MutAnyOrigin],
                  b: Pointer[Float32, MutAnyOrigin],
                  c: Pointer[Float32, MutAnyOrigin], n: Int32):
    var col = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var row = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    if row < Int(n) and col < Int(n):
        var acc: Float32 = Float32(0.0)
        for k in range(Int(n)):
            acc += a.unsafe_offset(row * Int(n) + k)[] * b.unsafe_offset(k * Int(n) + col)[]
        c.unsafe_offset(row * Int(n) + col)[] = acc


def run_case[n: Int, p: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime nn = n * n
    var ha = ctx.enqueue_create_host_buffer[DType.float32](nn)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nn):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var da = ctx.enqueue_create_buffer[DType.float32](nn)
    var d1 = ctx.enqueue_create_buffer[DType.float32](nn)
    var d2 = ctx.enqueue_create_buffer[DType.float32](nn)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    # binary exponentiation on device: result (d1) starts at identity,
    # base (d2) starts at A
    var hident = ctx.enqueue_create_host_buffer[DType.float32](nn)
    ctx.synchronize()
    for i in range(n):
        for j in range(n):
            hident[i * n + j] = Float32(1.0) if i == j else Float32(0.0)
    ctx.enqueue_copy(dst_buf=d1, src_buf=hident)
    ctx.enqueue_copy(dst_buf=d2, src_buf=ha)
    comptime grid = ceildiv(n, 16)
    var pp = p
    while pp > 0:
        if pp & 1:
            ctx.enqueue_function[matmul_kernel](d1, d2, da, Int32(n),
                grid_dim=(grid, grid), block_dim=(16, 16))
            # da now holds result; ping-pong back to d1
            ctx.enqueue_copy(dst_buf=d1, src_buf=da)
        pp = pp // 2
        if pp > 0:
            ctx.enqueue_function[matmul_kernel](d2, d2, da, Int32(n),
                grid_dim=(grid, grid), block_dim=(16, 16))
            ctx.enqueue_copy(dst_buf=d2, src_buf=da)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](nn)
    ctx.enqueue_copy(dst_buf=ho, src_buf=d1)
    ctx.synchronize()
    # fp64 host reference: binary exponentiation
    comptime refn = nn
    var cur = ctx.enqueue_create_host_buffer[DType.float64](nn)
    var bse = ctx.enqueue_create_host_buffer[DType.float64](nn)
    var nxt = ctx.enqueue_create_host_buffer[DType.float64](nn)
    ctx.synchronize()
    for i in range(n):
        for j in range(n):
            cur[i * n + j] = Float64(1.0) if i == j else Float64(0.0)
            bse[i * n + j] = Float64(ha[i * n + j])
    var q = p
    while q > 0:
        if q & 1:
            for i in range(n):
                for j in range(n):
                    var acc: Float64 = 0.0
                    for k in range(n):
                        acc += Float64(cur[i * n + k]) * Float64(bse[k * n + j])
                    nxt[i * n + j] = acc
            for i in range(nn):
                cur[i] = nxt[i]
        q = q // 2
        if q > 0:
            for i in range(n):
                for j in range(n):
                    var acc: Float64 = 0.0
                    for k in range(n):
                        acc += Float64(bse[i * n + k]) * Float64(bse[k * n + j])
                    nxt[i * n + j] = acc
            for i in range(nn):
                bse[i] = nxt[i]
    var worst: Float64 = 0.0
    for i in range(nn):
        var err = Float64(ho[i]) - Float64(cur[i])
        if err < 0: err = -err
        if err > worst: worst = err
    print("case n=", n, " P=", p, " ok (worst ", worst, ")")
    return worst < 1e-3


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[3, 2](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[4, 3](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[8, 5](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[32, 7](ctx, 0x5555555):
        print("FAILED")
        return
    if not run_case[64, 3](ctx, 0x6666666):
        print("FAILED")
        return
    print("matrix-power mojo: all ok")
