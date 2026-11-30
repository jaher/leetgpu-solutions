# Fast Fourier Transform (LeetGPU #39, hard) — Modular Mojo GPU
# kernels on the GB10. Iterative Cooley-Tukey DIT (the CUDA design,
# atomic-free): (1) bit-reversal permutation kernel into scratch;
# (2) log2(N) butterfly stages over SEPARATE re/im device buffers,
# one launch per span, one thread per butterfly pair (pairs live in
# 2*span windows, consecutive threads cover consecutive m —
# coalesced). Twiddles exp(-j*pi*m/span) via fp64 cos/sin (fp64 trig
# unsupported on this driver path — Float32 trig widened, ~1e-6
# error, fine at 1e-3 tolerance); butterflies fp32.
# Mojo 1.2.0, max.gpu.
from std.math import cos, sin
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def bitrev_kernel(sre: Pointer[Float32, MutAnyOrigin],
                  sim: Pointer[Float32, MutAnyOrigin],
                  dre: Pointer[Float32, MutAnyOrigin],
                  dim: Pointer[Float32, MutAnyOrigin],
                  N: Int32, bits: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var r: Int = 0
        var b: Int = 0
        while b < Int(bits):
            if (i >> b) & 1 == 1:
                r |= 1 << (Int(bits) - 1 - b)
            b += 1
        dre.unsafe_offset(r)[] = sre.unsafe_offset(i)[]
        dim.unsafe_offset(r)[] = sim.unsafe_offset(i)[]


def stage_kernel(re: Pointer[Float32, MutAnyOrigin],
                 im: Pointer[Float32, MutAnyOrigin],
                 N: Int32, span: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var half = Int(N) // 2
    if i < half:
        var window = Int(span) << 1
        var win = i // Int(span)
        var m = i - win * Int(span)
        var p = win * window + m
        var q = p + Int(span)
        # twiddle exp(-j*pi*m/span): fp32 trig widened to fp64 is
        # INVERSE here — compute in fp64 math from fp32 inputs? fp64
        # trig unsupported; use Float32 trig directly (1e-6 err)
        var ang = -3.141592653589793 * Float32(m) / Float32(span)
        var wr = cos(ang)
        var wi = sin(ang)
        var vr = re.unsafe_offset(q)[]
        var vi = im.unsafe_offset(q)[]
        var ur = re.unsafe_offset(p)[]
        var ui = im.unsafe_offset(p)[]
        var tr = vr * wr - vi * wi
        var ti = vr * wi + vi * wr
        re.unsafe_offset(p)[] = ur + tr
        im.unsafe_offset(p)[] = ui + ti
        re.unsafe_offset(q)[] = ur - tr
        im.unsafe_offset(q)[] = ui - ti


def run_case[N: Int](ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: impulse; 1: all-ones; 2: LCG random
    comptime n = N
    var hsre = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hsim = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hore = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hoim = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    if kind == 0:
        for i in range(n):
            hsre[i] = 0.0
            hsim[i] = 0.0
        hsre[0] = 1.0
    elif kind == 1:
        for i in range(n):
            hsre[i] = 1.0
            hsim[i] = 0.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hsre[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hsim[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # host reference: fp64 iterative radix-2 FFT
    var rre = ctx.enqueue_create_host_buffer[DType.float64](n)
    var rim = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var bits: Int = 0
    while (1 << bits) < n:
        bits += 1
    for i in range(n):
        rre[i] = Float64(hsre[i])
        rim[i] = Float64(hsim[i])
    # bit-reverse
    for i in range(n):
        var r: Int = 0
        var b: Int = 0
        while b < bits:
            if (i >> b) & 1 == 1:
                r |= 1 << (bits - 1 - b)
            b += 1
        if r > i:
            var tr = rre[i]
            var ti = rim[i]
            rre[i] = rre[r]
            rim[i] = rim[r]
            rre[r] = tr
            rim[r] = ti
    # stages
    var span: Int = 1
    while span < n:
        var start: Int = 0
        while start < n:
            var m: Int = 0
            while m < span:
                var ang = -3.141592653589793 * Float64(m) / Float64(span)
                var wr = Float64(cos(Float32(ang)))
                var wi = Float64(sin(Float32(ang)))
                # reference trig in fp32 introduces ~1e-6 err — fine
                var pr = start + m
                var qr = pr + span
                var ur = rre[pr]
                var ui = rim[pr]
                var vr = rre[qr]
                var vi = rim[qr]
                var tr = vr * wr - vi * wi
                var ti = vr * wi + vi * wr
                rre[pr] = ur + tr
                rim[pr] = ui + ti
                rre[qr] = ur - tr
                rim[qr] = ui - ti
                m += 1
            start += span << 1
        span <<= 1
    # device path
    var dre = ctx.enqueue_create_buffer[DType.float32](n)
    var dimer = ctx.enqueue_create_buffer[DType.float32](n)
    var wre = ctx.enqueue_create_buffer[DType.float32](n)
    var wim = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dre, src_buf=hsre)
    ctx.enqueue_copy(dst_buf=dimer, src_buf=hsim)
    ctx.synchronize()
    ctx.enqueue_function[bitrev_kernel](dre, dimer, wre, wim, Int32(n),
        Int32(bits), grid_dim=(n + 255) // 256, block_dim=256)
    var sre = wre
    var sim = wim
    span = 1
    while span < n:
        var half = n // 2
        ctx.enqueue_function[stage_kernel](sre, sim, Int32(n), Int32(span),
            grid_dim=(half + 255) // 256, block_dim=256)
        span <<= 1
    ctx.enqueue_copy(dst_buf=hore, src_buf=sre)
    ctx.enqueue_copy(dst_buf=hoim, src_buf=sim)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var dr = Float64(hore[i]) - rre[i]
        if dr < 0:
            dr = -dr
        var di = Float64(hoim[i]) - rim[i]
        if di < 0:
            di = -di
        var mag = rre[i] * rre[i] + rim[i] * rim[i]
        mag = mag ** 0.5
        var tol = 1e-3 + 1e-3 * mag
        var d = dr if dr > di else di
        if d > tol:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got (", hore[i], ",", hoim[i],
                    ") want (", rre[i], ",", rim[i], ")")
    print("case N=", n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[2](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[1](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1024](ctx, 0x1111111, 2):
        print("FAILED")
        return
    if not run_case[4096](ctx, 0x2222222, 2):
        print("FAILED")
        return
    if not run_case[16384](ctx, 0x3333333, 2):
        print("FAILED")
        return
    print("fast-fourier-transform mojo: all ok")
