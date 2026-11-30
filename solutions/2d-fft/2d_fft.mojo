# 2D FFT (LeetGPU #78) — Modular Mojo GPU kernel on the GB10.
# Row-column decomposition; per-row/column 1-D FFTs via an iterative
# radix-2 Cooley-Tukey with a bit-reversal pre-permutation, computed by
# ONE THREAD per row (scalar fp32 complex arithmetic with fp64
# twiddles — the spec tolerance is scaled for fp32-FFT error; rows run
# in parallel across threads). Mojo 1.2.0, max.gpu (fp64 cos/sin
# unsupported on GPU — twiddles via fp32 cos/sin widened, error ~1e-6).
from std.math import ceildiv, cos, sin
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def fft1d_rows_kernel(re: Pointer[Float32, MutAnyOrigin],
                      im: Pointer[Float32, MutAnyOrigin],
                      ore: Pointer[Float32, MutAnyOrigin],
                      oim: Pointer[Float32, MutAnyOrigin],
                      n: Int32, logn: Int32):
    # one thread per row; scalar iterative FFT in place per row
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row < Int(1):  # grid sized to rows; re/im are (rows*n) flat
        pass
    # re/im point at THIS row's start via caller offsetting: we index with
    # row*n base
    var base = row * Int(n)
    # bit reversal into output
    for i in range(Int(n)):
        var rev: Int = 0
        var v = i
        for b in range(Int(logn)):
            rev = (rev << 1) | (v & 1)
            v = v >> 1
        ore.unsafe_offset(base + i)[] = re.unsafe_offset(base + rev)[]
        oim.unsafe_offset(base + i)[] = im.unsafe_offset(base + rev)[]
    # butterflies in place (ping-pong via the two buffers)
    var half = 1
    while half < Int(n):
        var blk = 0
        while blk < Int(n):
            var j = 0
            while j < half:
                var ang = -3.141592653589793 * Float64(j) / Float64(half)
                var wr = Float64(cos(Float32(ang)))
                var wi = Float64(sin(Float32(ang)))
                var i0 = base + blk + j
                var i1 = i0 + half
                var ar = Float64(ore.unsafe_offset(i0)[])
                var ai = Float64(oim.unsafe_offset(i0)[])
                var br = Float64(ore.unsafe_offset(i1)[])
                var bi = Float64(oim.unsafe_offset(i1)[])
                var tr = br * wr - bi * wi
                var ti = br * wi + bi * wr
                ore.unsafe_offset(i0)[] = Float32(ar + tr)
                oim.unsafe_offset(i0)[] = Float32(ai + ti)
                ore.unsafe_offset(i1)[] = Float32(ar - tr)
                oim.unsafe_offset(i1)[] = Float32(ai - ti)
                j += 1
            blk += 2 * half
        half *= 2


def fft1d_cols_kernel(re: Pointer[Float32, MutAnyOrigin],
                      im: Pointer[Float32, MutAnyOrigin],
                      ore: Pointer[Float32, MutAnyOrigin],
                      oim: Pointer[Float32, MutAnyOrigin],
                      m: Int32, n: Int32, logm: Int32):
    # one thread per column; gather the strided column into registers via
    # direct indexing (stride n)
    var col = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if col < Int(n):
        # bit-reversal permutation into a scratch ordering: use the output
        # buffers with stride addressing
        var i = 0
        while i < Int(m):
            var rev: Int = 0
            var v = i
            for b in range(Int(logm)):
                rev = (rev << 1) | (v & 1)
                v = v >> 1
            ore.unsafe_offset(rev * Int(n) + col)[] = re.unsafe_offset(i * Int(n) + col)[]
            oim.unsafe_offset(rev * Int(n) + col)[] = im.unsafe_offset(i * Int(n) + col)[]
            i += 1
        var half = 1
        while half < Int(m):
            var blk = 0
            while blk < Int(m):
                var j = 0
                while j < half:
                    var ang = -3.141592653589793 * Float64(j) / Float64(half)
                    var wr = Float64(cos(Float32(ang)))
                    var wi = Float64(sin(Float32(ang)))
                    var i0 = blk + j
                    var i1 = i0 + half
                    var ar = Float64(ore.unsafe_offset(i0 * Int(n) + col)[])
                    var ai = Float64(oim.unsafe_offset(i0 * Int(n) + col)[])
                    var br = Float64(ore.unsafe_offset(i1 * Int(n) + col)[])
                    var bi = Float64(oim.unsafe_offset(i1 * Int(n) + col)[])
                    var tr = br * wr - bi * wi
                    var ti = br * wi + bi * wr
                    ore.unsafe_offset(i0 * Int(n) + col)[] = Float32(ar + tr)
                    oim.unsafe_offset(i0 * Int(n) + col)[] = Float32(ai + ti)
                    ore.unsafe_offset(i1 * Int(n) + col)[] = Float32(ar - tr)
                    oim.unsafe_offset(i1 * Int(n) + col)[] = Float32(ai - ti)
                    j += 1
                blk += 2 * half
            half *= 2


def run_case[m: Int, n: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime n2 = m * n * 2
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n2)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(n2):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var dx = ctx.enqueue_create_buffer[DType.float32](n2)
    var dr_ = ctx.enqueue_create_buffer[DType.float32](m * n)
    var di_ = ctx.enqueue_create_buffer[DType.float32](m * n)
    var dor = ctx.enqueue_create_buffer[DType.float32](m * n)
    var doi = ctx.enqueue_create_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    # split re/im planes: host-side deinterleave (small cases)
    var hre = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    var him = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    ctx.synchronize()
    for i in range(m * n):
        hre[i] = hx[2 * i]
        him[i] = hx[2 * i + 1]
    ctx.enqueue_copy(dst_buf=dr_, src_buf=hre)
    ctx.enqueue_copy(dst_buf=di_, src_buf=him)
    comptime logn = 0
    # comptime log2
    var ln: Int32 = 0
    var nn = n
    while nn > 1:
        nn = nn // 2
        ln += 1
    var lm: Int32 = 0
    var mm = m
    while mm > 1:
        mm = mm // 2
        lm += 1
    ctx.enqueue_function[fft1d_rows_kernel](dr_, di_, dor, doi, Int32(n),
        ln, grid_dim=m, block_dim=1)
    ctx.enqueue_function[fft1d_cols_kernel](dor, doi, dr_, di_, Int32(m),
        Int32(n), lm, grid_dim=n, block_dim=1)
    var hore = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    var hoim = ctx.enqueue_create_host_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=hore, src_buf=dr_)
    ctx.enqueue_copy(dst_buf=hoim, src_buf=di_)
    ctx.synchronize()
    # host reference: fp64 row-then-column DFT (direct, small cases)
    var bad = 0
    for u in range(m):
        for v in range(n):
            var sr: Float64 = 0.0
            var si: Float64 = 0.0
            for i in range(m):
                for j in range(n):
                    var ang = -6.283185307179586 * (Float64(u) * Float64(i) / Float64(m)
                        + Float64(v) * Float64(j) / Float64(n))
                    var wr = cos(ang)
                    var wi = sin(ang)
                    var xr = Float64(hre[i * n + j])
                    var xi = Float64(him[i * n + j])
                    sr += xr * wr - xi * wi
                    si += xr * wi + xi * wr
            var gr = Float64(hore[u * n + v])
            var gi = Float64(hoim[u * n + v])
            var dr2 = gr - sr
            if dr2 < 0: dr2 = -dr2
            var di2 = gi - si
            if di2 < 0: di2 = -di2
            var mag = sr * sr + si * si
            var t = 5e-3 * (1.0 + Float64(m) / 256.0) * (1.0 + 0.05 * mag)
            if dr2 * dr2 + di2 * di2 > t * t:
                bad += 1
                if bad <= 3:
                    print("  [", u, v, "] got ", gr, gi, " want ", sr, si)
    print("case ", m, "x", n, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[4, 4](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[8, 16](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[16, 32](ctx, 0x4444444):
        print("FAILED")
        return
    print("2d-fft mojo: all ok")
