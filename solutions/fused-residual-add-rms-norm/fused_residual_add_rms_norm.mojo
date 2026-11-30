# Fused Residual Add + RMS Norm (LeetGPU #83) — Modular Mojo GPU kernels
# on the GB10. z = x + residual; out[i,j] = z / sqrt(mean(z_i^2)+eps) *
# w[j], per row over C. Kernel 1: one block of 256 lanes per row,
# grid-strided sum of squares into per-lane partial slots (no atomics —
# one owner per slot). Kernel 2: one block per row, lane 0 serially
# folds the row's 256 partials into inv_rms and writes it to a per-row
# slot. Kernel 3: one block of 256 lanes per row re-adds x+r and scales
# by inv_rms * w (z never hits global memory). Mojo 1.2.0, max.gpu.
from std.math import ceildiv, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def s2_kernel(x: Pointer[Float32, MutAnyOrigin],
              r: Pointer[Float32, MutAnyOrigin],
              part: Pointer[Float32, MutAnyOrigin],
              C: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var nl = Int(block_dim.x)
    var base = row * Int(C)
    var s2: Float64 = 0.0
    var j = lane
    while j < Int(C):
        var z = Float64(x.unsafe_offset(base + j)[]) + Float64(
            r.unsafe_offset(base + j)[])
        s2 += z * z
        j += nl
    part.unsafe_offset(row * 256 + lane)[] = Float32(s2)


def fold_kernel(part: Pointer[Float32, MutAnyOrigin],
                inv: Pointer[Float32, MutAnyOrigin],
                C: Int32, eps: Float32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    if lane == 0:
        var s2: Float64 = 0.0
        var l: Int = 0
        while l < 256:
            s2 += Float64(part.unsafe_offset(row * 256 + l)[])
            l += 1
        inv.unsafe_offset(row)[] = Float32(
            1.0 / sqrt(s2 / Float64(C) + Float64(eps)))


def scale_kernel(x: Pointer[Float32, MutAnyOrigin],
                 r: Pointer[Float32, MutAnyOrigin],
                 w: Pointer[Float32, MutAnyOrigin],
                 inv: Pointer[Float32, MutAnyOrigin],
                 o: Pointer[Float32, MutAnyOrigin],
                 C: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var nl = Int(block_dim.x)
    var base = row * Int(C)
    var iv = Float64(inv.unsafe_offset(row)[])
    var j = lane
    while j < Int(C):
        var z = Float64(x.unsafe_offset(base + j)[]) + Float64(
            r.unsafe_offset(base + j)[])
        o.unsafe_offset(base + j)[] = Float32(z * iv * Float64(
            w.unsafe_offset(j)[]))
        j += nl


def run_case[N: Int, C: Int](ctx: DeviceContext, seed: UInt64,
        zero_x: Bool) raises -> Bool:
    comptime n = N * C
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hr = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](C)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = 0.0 if zero_x else Float32(
            (rng_state >> 33) % 20000) / 1000.0 - 10.0
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hr[i] = Float32((rng_state >> 33) % 20000) / 1000.0 - 10.0
    for j in range(C):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hw[j] = Float32((rng_state >> 33) % 1500) / 1000.0 + 0.5
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    for i in range(N):
        var s2: Float64 = 0.0
        var base = i * C
        for j in range(C):
            var z = Float64(hx[base + j]) + Float64(hr[base + j])
            s2 += z * z
        var iv = 1.0 / sqrt(s2 / Float64(C) + 1e-5)
        for j in range(C):
            var z = Float64(hx[base + j]) + Float64(hr[base + j])
            href[base + j] = z * iv * Float64(hw[j])
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var dr = ctx.enqueue_create_buffer[DType.float32](n)
    var dw = ctx.enqueue_create_buffer[DType.float32](C)
    var do_ = ctx.enqueue_create_buffer[DType.float32](n)
    var dpart = ctx.enqueue_create_buffer[DType.float32](N * 256)
    var dinv = ctx.enqueue_create_buffer[DType.float32](N)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dr, src_buf=hr)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.synchronize()
    ctx.enqueue_function[s2_kernel](dx, dr, dpart, Int32(C), grid_dim=N,
        block_dim=256)
    ctx.enqueue_function[fold_kernel](dpart, dinv, Int32(C), Float32(1e-5),
        grid_dim=N, block_dim=256)
    ctx.enqueue_function[scale_kernel](dx, dr, dw, dinv, do_, Int32(C),
        grid_dim=N, block_dim=256)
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
        if diff > 1e-4 + 1e-4 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case N=", N, " C=", C, " zero_x=", zero_x, " ok (bad ", bad,
          ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1](ctx, 0x1111111, False):
        print("FAILED")
        return
    if not run_case[1, 4](ctx, 0x2222222, False):
        print("FAILED")
        return
    if not run_case[4, 4](ctx, 0x3333333, False):
        print("FAILED")
        return
    if not run_case[16, 64](ctx, 0x4444444, False):
        print("FAILED")
        return
    if not run_case[32, 256](ctx, 0x5555555, False):
        print("FAILED")
        return
    if not run_case[512, 4096](ctx, 0x6666666, False):
        print("FAILED")
        return
    print("fused-residual-add-rms-norm mojo: all ok")
