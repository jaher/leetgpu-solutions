# Fused Gate-Up Projection with SiLU (LeetGPU #146, hard) — Modular
# Mojo GPU kernel on the GB10. One thread per (m, i): fp64 dots over H
# for the gate column i and the up column I+i (W row-major (H, 2I)),
# then output = g/(1+e^-g)·u. fp32 I/O, fp64 accumulation.
# Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def gateup_kernel(x: Pointer[Float32, MutAnyOrigin],
                  w: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin],
                  H: Int32, I: Int32, M: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(I):
        var m = t // Int(I)
        var i = t % Int(I)
        var accg: Float32 = 0.0
        var accu: Float32 = 0.0
        var h: Int = 0
        while h < Int(H):
            var xv = Float32(x.unsafe_offset(m * Int(H) + h)[])
            accg += xv * Float32(w.unsafe_offset(h * 2 * Int(I) + i)[])
            accu += xv * Float32(w.unsafe_offset(h * 2 * Int(I) + Int(I) + i)[])
            h += 1
        var g = accg
        o.unsafe_offset(t)[] = Float32(g / (1.0 + exp(-g)) * accu)


def run_case[M: Int, H: Int, I: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random; 2: scaled (gate ~ ±20)
    comptime m_n = M
    comptime h_n = H
    comptime i_n = I
    var hx = ctx.enqueue_create_host_buffer[DType.float32](m_n * h_n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](h_n * 2 * i_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](m_n * i_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hx[0] = 1.0
        hx[3] = 1.0
        hw[0] = 1.0
        hw[2] = 1.0
        hw[5] = 1.0
        hw[7] = 1.0
    else:
        var scale: Float64 = 1.0
        if kind == 2:
            scale = 5.0
        for i in range(m_n * h_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(h_n * 2 * i_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((Float64((rng_state >> 33) % 2000) /
                1000.0 - 1.0) * scale)
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](m_n * i_n)
    ctx.synchronize()
    for m in range(m_n):
        for i in range(i_n):
            var accg: Float64 = 0.0
            var accu: Float64 = 0.0
            for h in range(h_n):
                var xv = Float64(hx[m * h_n + h])
                accg += xv * Float64(hw[h * 2 * i_n + i])
                accu += xv * Float64(hw[h * 2 * i_n + i_n + i])
            href[m * i_n + i] = accg / (1.0 + exp(-accg)) * accu
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](m_n * h_n)
    var dw = ctx.enqueue_create_buffer[DType.float32](h_n * 2 * i_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](m_n * i_n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.synchronize()
    ctx.enqueue_function[gateup_kernel](dx, dw, do_, Int32(h_n),
        Int32(i_n), Int32(m_n), grid_dim=(m_n * i_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(m_n * i_n):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", m_n, " H=", h_n, " I=", i_n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 16, 8](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[4, 1, 8](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[4, 16, 1](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[8, 64, 32](ctx, 0x4444444, 2):
        print("FAILED")
        return
    if not run_case[32, 128, 256](ctx, 0x5555555, 1):
        print("FAILED")
        return
    print("fused-gate-up-silu mojo: all ok")
