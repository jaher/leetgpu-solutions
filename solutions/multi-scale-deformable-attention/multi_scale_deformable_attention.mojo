# Multi-Scale Deformable Attention (LeetGPU #123, hard) — Modular Mojo
# GPU kernel on the GB10. One thread per (q, h, d): loops (l, p)
# samples and the 4 bilinear corners in fp64; the level's (Hl, Wl) and
# prefix-sum start come from device-side tables; corners outside the
# level grid contribute zero (zero-padding, align_corners=False
# half-pixel convention).
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import floor
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def msda_kernel(v: Pointer[Float32, MutAnyOrigin],
                shapes: Pointer[Int32, MutAnyOrigin],
                starts: Pointer[Int32, MutAnyOrigin],
                loc: Pointer[Float32, MutAnyOrigin],
                w: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                D: Int32, L: Int32, P: Int32, H: Int32, Q: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(Q) * Int(H) * Int(D):
        var d = t % Int(D)
        var h = (t // Int(D)) % Int(H)
        var q = t // (Int(D) * Int(H))
        var acc: Float64 = 0.0
        var l: Int = 0
        while l < Int(L):
            var hl = Int(shapes.unsafe_offset(l * 2)[])
            var wl = Int(shapes.unsafe_offset(l * 2 + 1)[])
            var st = Int(starts.unsafe_offset(l)[])
            var p: Int = 0
            while p < Int(P):
                var base = ((q * Int(H) + h) * Int(L) + l) * Int(P) + p
                var lx = Float64(loc.unsafe_offset(base * 2)[])
                var ly = Float64(loc.unsafe_offset(base * 2 + 1)[])
                var aw = Float64(w.unsafe_offset(base)[])
                var x = lx * Float64(wl) - 0.5
                var y = ly * Float64(hl) - 0.5
                var x0 = floor(x)
                var y0 = floor(y)
                var dx = x - x0
                var dy = y - y0
                var i: Int = 0
                while i < 2:
                    var j: Int = 0
                    while j < 2:
                        var rr = Int(y0) + i
                        var cc = Int(x0) + j
                        var wy: Float64 = dy if i == 1 else (1.0 - dy)
                        var wx: Float64 = dx if j == 1 else (1.0 - dx)
                        var ww = aw * wy * wx
                        if rr >= 0 and rr < hl and cc >= 0 and cc < wl:
                            var vidx = st + rr * wl + cc
                            acc += ww * Float64(v.unsafe_offset(
                                vidx * Int(H) * Int(D) + h * Int(D) + d)[])
                        j += 1
                    i += 1
                p += 1
            l += 1
        o.unsafe_offset((q * Int(H) + h) * Int(D) + d)[] = Float32(acc)


def run_case[Qn: Int, Hn: Int, Dn: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random in-range; 2: out-of-range
    comptime q_n = Qn
    comptime h_n = Hn
    comptime d_n = Dn
    comptime l_n = 2
    comptime p_n = 1
    # fixed shapes (2,2) + (1,1) like the statement; total 5
    comptime total = 5
    var hv = ctx.enqueue_create_host_buffer[DType.float32](total * h_n * d_n)
    var hshapes = ctx.enqueue_create_host_buffer[DType.int32](l_n * 2)
    var hstarts = ctx.enqueue_create_host_buffer[DType.int32](l_n)
    var hloc = ctx.enqueue_create_host_buffer[DType.float32](
        q_n * h_n * l_n * p_n * 2)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](
        q_n * h_n * l_n * p_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](q_n * h_n * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    hshapes[0] = 2
    hshapes[1] = 2
    hshapes[2] = 1
    hshapes[3] = 1
    hstarts[0] = 0
    hstarts[1] = 4
    if kind == 0:
        # statement example values (single head/head_dim 1 — but we
        # support D=1 via the comptime param)
        hv[0] = 1.0
        hv[1] = 2.0
        hv[2] = 3.0
        hv[3] = 4.0
        hv[4] = 10.0
        hloc[0] = 0.5
        hloc[1] = 0.5
        hloc[2] = 0.5
        hloc[3] = 0.5
        hloc[4] = 1.0
        hloc[5] = 1.0
        hloc[6] = 0.5
        hloc[7] = 0.5
        hw[0] = 0.5
        hw[1] = 0.5
        hw[2] = 0.75
        hw[3] = 0.25
    else:
        for i in range(total * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(q_n * h_n * l_n * p_n * 2):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var v = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            if kind == 2:
                v = v * 0.75 + 0.5   # [-0.25, 1.25]
            hloc[i] = v
        for i in range(q_n * h_n * l_n * p_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var rref = ctx.enqueue_create_host_buffer[DType.float64](q_n * h_n * d_n)
    ctx.synchronize()
    for q in range(q_n):
        for h in range(h_n):
            for d in range(d_n):
                var acc: Float64 = 0.0
                for l in range(l_n):
                    var hl = Int(hshapes[l * 2])
                    var wl = Int(hshapes[l * 2 + 1])
                    var st = Int(hstarts[l])
                    for p in range(p_n):
                        var base = ((q * h_n + h) * l_n + l) * p_n + p
                        var lx = Float64(hloc[base * 2])
                        var ly = Float64(hloc[base * 2 + 1])
                        var aw = Float64(hw[base])
                        var x = lx * Float64(wl) - 0.5
                        var y = ly * Float64(hl) - 0.5
                        var x0 = floor(x)
                        var y0 = floor(y)
                        var dx = x - x0
                        var dy = y - y0
                        for i in range(2):
                            for j in range(2):
                                var rr = Int(y0) + i
                                var cc = Int(x0) + j
                                if rr >= 0 and rr < hl and cc >= 0 and cc < wl:
                                    var wy: Float64 = dy if i == 1 else (1.0 - dy)
                                    var wx: Float64 = dx if j == 1 else (1.0 - dx)
                                    acc += aw * wy * wx * Float64(
                                        hv[(st + rr * wl + cc) * h_n * d_n +
                                           h * d_n + d])
                rref[(q * h_n + h) * d_n + d] = acc
    # device path
    var dv = ctx.enqueue_create_buffer[DType.float32](total * h_n * d_n)
    var dshapes = ctx.enqueue_create_buffer[DType.int32](l_n * 2)
    var dstarts = ctx.enqueue_create_buffer[DType.int32](l_n)
    var dloc = ctx.enqueue_create_buffer[DType.float32](
        q_n * h_n * l_n * p_n * 2)
    var dw = ctx.enqueue_create_buffer[DType.float32](q_n * h_n * l_n * p_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](q_n * h_n * d_n)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.enqueue_copy(dst_buf=dshapes, src_buf=hshapes)
    ctx.enqueue_copy(dst_buf=dstarts, src_buf=hstarts)
    ctx.enqueue_copy(dst_buf=dloc, src_buf=hloc)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.synchronize()
    var total2 = q_n * h_n * d_n
    ctx.enqueue_function[msda_kernel](dv, dshapes, dstarts, dloc, dw, do_,
        Int32(d_n), Int32(l_n), Int32(p_n), Int32(h_n), Int32(q_n),
        grid_dim=(total2 + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(q_n * h_n * d_n):
        var got = Float64(ho[i])
        var want = rref[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case Q=", q_n, " H=", h_n, " D=", d_n, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 1, 1](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[4, 2, 4](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[4, 2, 4](ctx, 0x2222222, 2):
        print("FAILED")
        return
    if not run_case[16, 4, 8](ctx, 0x3333333, 2):
        print("FAILED")
        return
    print("multi-scale-deformable-attention mojo: all ok")
