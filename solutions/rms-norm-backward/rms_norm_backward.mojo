# RMS Norm Backward (LeetGPU #142, medium) — Modular Mojo GPU kernels
# on the GB10. Two kernels (stats recomputed, fp64):
#   dx_kernel: one thread per row — serial C-passes: mean-square → r,
#     dot = Σ g·xhat, dx = r(g − xhat·dot/C) stored.
#   dw_kernel: thread per column j — strided row loop accumulating
#     dweight_j = Σ_i dy_ij·xhat_ij (xhat recomputed per row).
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def dx_kernel(x: Pointer[Float32, MutAnyOrigin],
              dy: Pointer[Float32, MutAnyOrigin],
              w: Pointer[Float32, MutAnyOrigin],
              dx: Pointer[Float32, MutAnyOrigin],
              C: Int32, eps: Float64):
    var i = Int(block_idx.x)
    var inv_c = 1.0 / Float64(C)
    var sq: Float64 = 0.0
    var j: Int = 0
    while j < Int(C):
        var xv = Float64(x.unsafe_offset(i * Int(C) + j)[])
        sq += xv * xv
        j += 1
    var r = 1.0 / sqrt(sq * inv_c + eps)
    var dot: Float64 = 0.0
    j = 0
    while j < Int(C):
        var xv = Float64(x.unsafe_offset(i * Int(C) + j)[]) * r
        var g = Float64(dy.unsafe_offset(i * Int(C) + j)[]) * \
            Float64(w.unsafe_offset(j)[])
        dot += g * xv
        j += 1
    j = 0
    while j < Int(C):
        var xhat = Float64(x.unsafe_offset(i * Int(C) + j)[]) * r
        var g = Float64(dy.unsafe_offset(i * Int(C) + j)[]) * \
            Float64(w.unsafe_offset(j)[])
        dx.unsafe_offset(i * Int(C) + j)[] = Float32(
            r * (g - xhat * (dot * inv_c)))
        j += 1


def dw_kernel(x: Pointer[Float32, MutAnyOrigin],
              dy: Pointer[Float32, MutAnyOrigin],
              w: Pointer[Float32, MutAnyOrigin],
              dw: Pointer[Float32, MutAnyOrigin],
              N: Int32, C: Int32, eps: Float64):
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(C):
        var inv_c = 1.0 / Float64(C)
        var acc: Float64 = 0.0
        var i: Int = 0
        while i < Int(N):
            var xv = Float64(x.unsafe_offset(i * Int(C) + j)[])
            var sq: Float64 = 0.0
            # recomputed row stat — each column thread re-walks the row
            var k: Int = 0
            while k < Int(C):
                var xv2 = Float64(x.unsafe_offset(i * Int(C) + k)[])
                sq += xv2 * xv2
                k += 1
            var r = 1.0 / sqrt(sq * inv_c + eps)
            acc += Float64(dy.unsafe_offset(i * Int(C) + j)[]) * (xv * r)
            i += 1
        dw.unsafe_offset(j)[] = Float32(acc)


def run_case[N: Int, C: Int](ctx: DeviceContext, eps: Float64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: zero dy; 3: zero x;
    # 4: extremes
    comptime n = N
    comptime c_n = C
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hdy = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](c_n)
    var hdx = ctx.enqueue_create_host_buffer[DType.float32](n * c_n)
    var hdw = ctx.enqueue_create_host_buffer[DType.float32](c_n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x142142142
    if kind == 0:
        hx[0] = 1.0
        hx[1] = -1.0
        hx[2] = 1.0
        hx[3] = -1.0
        hx[4] = 2.0
        hx[5] = 0.0
        hx[6] = 0.0
        hx[7] = 0.0
        hdy[0] = 1.0
        hdy[1] = 1.0
        hdy[2] = 1.0
        hdy[3] = 1.0
        hdy[4] = 1.0
        hdy[5] = 0.0
        hdy[6] = 0.0
        hdy[7] = 1.0
        hw[0] = 1.0
        hw[1] = 2.0
        hw[2] = 0.5
        hw[3] = 1.0
    elif kind == 2:
        for i in range(n * c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            hdy[i] = 0.0
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    elif kind == 3:
        for i in range(n * c_n):
            hx[i] = 0.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hdy[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    elif kind == 4:
        for i in range(n):
            for j in range(c_n):
                hx[i * c_n + j] = 250.0 if (i + j) % 2 == 0 else -250.0
                rng_state = rng_state * 6364136223846793005 + 1442695040888963407
                hdy[i * c_n + j] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    else:
        for i in range(n * c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hdy[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for j in range(c_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[j] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    # fp64 host reference
    var rdx = ctx.enqueue_create_host_buffer[DType.float64](n * c_n)
    var rdw = ctx.enqueue_create_host_buffer[DType.float64](c_n)
    var rr = ctx.enqueue_create_host_buffer[DType.float64](n)
    var rxhat = ctx.enqueue_create_host_buffer[DType.float64](n * c_n)
    var rdot = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var inv_c = 1.0 / Float64(c_n)
    for i in range(n):
        var sq: Float64 = 0.0
        for j in range(c_n):
            var xv = Float64(hx[i * c_n + j])
            sq += xv * xv
        rr[i] = 1.0 / sqrt(sq * inv_c + eps)
        for j in range(c_n):
            rxhat[i * c_n + j] = Float64(hx[i * c_n + j]) * rr[i]
    for i in range(n):
        var dot: Float64 = 0.0
        for j in range(c_n):
            var g = Float64(hdy[i * c_n + j]) * Float64(hw[j])
            dot += g * rxhat[i * c_n + j]
        rdot[i] = dot
    for i in range(n):
        for j in range(c_n):
            var g = Float64(hdy[i * c_n + j]) * Float64(hw[j])
            rdx[i * c_n + j] = rr[i] * (g - rxhat[i * c_n + j] *
                (rdot[i] * inv_c))
    for j in range(c_n):
        var acc: Float64 = 0.0
        for i in range(n):
            acc += Float64(hdy[i * c_n + j]) * rxhat[i * c_n + j]
        rdw[j] = acc
    # device path
    var dx_ = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var ddy = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var dw = ctx.enqueue_create_buffer[DType.float32](c_n)
    var ddx = ctx.enqueue_create_buffer[DType.float32](n * c_n)
    var ddw = ctx.enqueue_create_buffer[DType.float32](c_n)
    ctx.enqueue_copy(dst_buf=dx_, src_buf=hx)
    ctx.enqueue_copy(dst_buf=ddy, src_buf=hdy)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.synchronize()
    ctx.enqueue_function[dx_kernel](dx_, ddy, dw, ddx, Int32(c_n),
        Float64(eps), grid_dim=n, block_dim=1)
    ctx.enqueue_function[dw_kernel](dx_, ddy, dw, ddw, Int32(n),
        Int32(c_n), Float64(eps), grid_dim=(c_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=hdx, src_buf=ddx)
    ctx.enqueue_copy(dst_buf=hdw, src_buf=ddw)
    ctx.synchronize()
    var bad = 0
    for i in range(n * c_n):
        var got = Float64(hdx[i])
        var want = rdx[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  dx[", i, "] got ", got, " want ", want)
    for j in range(c_n):
        var got = Float64(hdw[j])
        var want = rdw[j]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  dw[", j, "] got ", got, " want ", want)
    print("case N=", n, " C=", c_n, " eps=", eps, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 4](ctx, 1e-5, 0):
        print("FAILED")
        return
    if not run_case[1, 16](ctx, 1e-5, 1):
        print("FAILED")
        return
    if not run_case[8, 1](ctx, 1e-5, 1):
        print("FAILED")
        return
    if not run_case[4, 8](ctx, 1e-5, 2):
        print("FAILED")
        return
    if not run_case[4, 8](ctx, 1e-5, 3):
        print("FAILED")
        return
    if not run_case[4, 8](ctx, 1e-6, 4):
        print("FAILED")
        return
    if not run_case[64, 256](ctx, 1e-5, 1):
        print("FAILED")
        return
    print("rms-norm-backward mojo: all ok")
