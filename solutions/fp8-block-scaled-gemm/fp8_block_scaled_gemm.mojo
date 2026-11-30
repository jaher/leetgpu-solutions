# FP8 Block-Scaled GEMM (LeetGPU #140, hard) — Modular Mojo GPU kernel
# on the GB10. y[m,n] = Σ_k e4m3(x_q[m,k])·x_scales[m,k//128] ·
# e4m3(w_q[n,k])·w_scales[n,k//128]. E4M3 decode via an inline
# bit-math formula (1 sign, 4 exp, 3 mantissa; denormals e=0:
# 2^-6·m/8; the 0x7F/0xFF NaN payloads are excluded by the problem's
# finite-payload constraint). Scales folded per 128-block; fp64
# accumulate; fp16 store via Pointer[Float16] (the #89/#37 pattern).
# Mojo 1.2.0, max.gpu.
from std.math import exp2
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def e4m3_decode(b: UInt8) -> Float32:
    var bi = UInt32(b)
    var sign: Float32 = 1.0
    if bi >= 128:
        sign = -1.0
        bi -= 128
    var e = bi >> 3
    var mant = Float32(bi & 7) / 8.0
    var val: Float32
    if e >= 1:
        val = exp2(Float32(e) - 7.0) * (1.0 + mant)
    else:
        val = Float32(exp2(-6.0)) * mant
    return sign * val


def gemm_kernel(xq: Pointer[UInt8, MutAnyOrigin],
                wq: Pointer[UInt8, MutAnyOrigin],
                xs: Pointer[Float32, MutAnyOrigin],
                ws: Pointer[Float32, MutAnyOrigin],
                y: Pointer[Float16, MutAnyOrigin],
                K: Int32, N: Int32, M: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(N):
        var m = t // Int(N)
        var n = t % Int(N)
        var acc: Float32 = 0.0
        var kb: Int = 0
        while kb < Int(K):
            var xscl = Float32(xs.unsafe_offset(
                m * (Int(K) // 128) + kb // 128)[])
            var wscl = Float32(ws.unsafe_offset(
                n * (Int(K) // 128) + kb // 128)[])
            var k: Int = 0
            while k < 128 and kb + k < Int(K):
                var xv = e4m3_decode(xq.unsafe_offset(m * Int(K) + kb + k)[])
                var wv = e4m3_decode(wq.unsafe_offset(n * Int(K) + kb + k)[])
                acc += xv * xscl * wv * wscl
                k += 1
            kb += 128
        y.unsafe_offset(t)[] = Float16(acc)


def run_case[Mn: Int, Nn: Int, Kn: Int](ctx: DeviceContext,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random
    comptime m_n = Mn
    comptime n_n = Nn
    comptime k_n = Kn
    var hxq = ctx.enqueue_create_host_buffer[DType.uint8](m_n * k_n)
    var hwq = ctx.enqueue_create_host_buffer[DType.uint8](n_n * k_n)
    var hxs = ctx.enqueue_create_host_buffer[DType.float32](m_n * (k_n // 128))
    var hws = ctx.enqueue_create_host_buffer[DType.float32](n_n * (k_n // 128))
    var hy = ctx.enqueue_create_host_buffer[DType.float16](m_n * n_n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x140140140
    if kind == 0:
        for i in range(k_n):
            hxq[i] = 0x38
            hxq[k_n + i] = 0x30
            hwq[i] = 0x40
            hwq[k_n + i] = 0xB8
        for i in range(m_n * (k_n // 128)):
            hxs[i] = 1.0
            hws[i] = 1.0
    else:
        for i in range(m_n * k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var b = (rng_state >> 33) % 250
            hxq[i] = UInt8(b)
        for i in range(n_n * k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var b = (rng_state >> 33) % 250
            hwq[i] = UInt8(b)
        for i in range(m_n * (k_n // 128)):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hxs[i] = Float32((rng_state >> 33) % 30) / 100.0 + 0.01
        for i in range(n_n * (k_n // 128)):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hws[i] = Float32((rng_state >> 33) % 30) / 100.0 + 0.01
    # fp64 host reference (same decode formula)
    var href = ctx.enqueue_create_host_buffer[DType.float64](m_n * n_n)
    ctx.synchronize()
    for m in range(m_n):
        for n in range(n_n):
            var acc: Float64 = 0.0
            for k in range(k_n):
                var xb = hxq[m * k_n + k]
                var bi = UInt32(xb)
                var xsign: Float64 = 1.0
                if bi >= 128:
                    xsign = -1.0
                    bi -= 128
                var xe = bi >> 3
                var xmant = Float64(bi & 7) / 8.0
                var xval: Float64
                if xe >= 1:
                    xval = exp2(Float64(xe) - 7.0) * (1.0 + xmant)
                else:
                    xval = exp2(-6.0) * xmant
                var wb = hwq[n * k_n + k]
                var biw = UInt32(wb)
                var wsign: Float64 = 1.0
                if biw >= 128:
                    wsign = -1.0
                    biw -= 128
                var we = biw >> 3
                var wmant = Float64(biw & 7) / 8.0
                var wval: Float64
                if we >= 1:
                    wval = exp2(Float64(we) - 7.0) * (1.0 + wmant)
                else:
                    wval = exp2(-6.0) * wmant
                acc += xsign * xval * Float64(hxs[m * (k_n // 128) + k // 128]) * \
                    wsign * wval * Float64(hws[n * (k_n // 128) + k // 128])
            href[m * n_n + n] = acc
    # device path
    var dxq = ctx.enqueue_create_buffer[DType.uint8](m_n * k_n)
    var dwq = ctx.enqueue_create_buffer[DType.uint8](n_n * k_n)
    var dxs = ctx.enqueue_create_buffer[DType.float32](m_n * (k_n // 128))
    var dws = ctx.enqueue_create_buffer[DType.float32](n_n * (k_n // 128))
    var dy = ctx.enqueue_create_buffer[DType.float16](m_n * n_n)
    ctx.enqueue_copy(dst_buf=dxq, src_buf=hxq)
    ctx.enqueue_copy(dst_buf=dwq, src_buf=hwq)
    ctx.enqueue_copy(dst_buf=dxs, src_buf=hxs)
    ctx.enqueue_copy(dst_buf=dws, src_buf=hws)
    ctx.synchronize()
    ctx.enqueue_function[gemm_kernel](dxq, dwq, dxs, dws, dy, Int32(k_n),
        Int32(n_n), Int32(m_n), grid_dim=(m_n * n_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var bad = 0
    for i in range(m_n * n_n):
        var got = Float32(hy[i])
        var want = href[i]
        var diff = Float64(got) - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 0.5 + 0.01 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", m_n, " N=", n_n, " K=", k_n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 128](ctx, 0):
        print("FAILED")
        return
    if not run_case[1, 1, 128](ctx, 1):
        print("FAILED")
        return
    if not run_case[4, 8, 128](ctx, 1):
        print("FAILED")
        return
    if not run_case[16, 16, 512](ctx, 1):
        print("FAILED")
        return
    if not run_case[8, 8, 1024](ctx, 1):
        print("FAILED")
        return
    print("fp8-block-scaled-gemm mojo: all ok")
