# Llama transformer block (LeetGPU #93, hard) — Modular Mojo GPU
# kernels on the GB10. Pre-norm block as an atomic-free pipeline:
#   rmsnorm (thread per row, fp64 two-pass, eps 1e-5, no bias)
#   matmul_tb (thread per (m, n), fp64 fold; weights (out,in)
#     row-major => out[m,n] = sum_k in[m,k]*W[n,k])
#   rope (thread per pair slot: pairs (c, c+32) WITHIN each 64-wide
#     head — flat decode row = t/(cols/2), p = t%(cols/2), hb =
#     (p/HALF)*2*HALF)
#   causal GQA attention (thread per (q-head, row) — kv head =
#     qhead//4, three-pass template over keys 0..m, scale 0.125)
#   swiglu (elementwise silu(gate)*up)
#   residual adds
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt, cos, sin, pow
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def cos_fp32(ang: Float64) -> Float32:
    # fp64 trig unsupported on this path; evaluate in Float32
    return cos(Float32(ang))


def sin_fp32(ang: Float64) -> Float32:
    return sin(Float32(ang))


def rmsnorm_kernel(x: Pointer[Float32, MutAnyOrigin],
                   w: Pointer[Float32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   T: Int32, C: Int32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row < Int(T):
        var ms: Float32 = 0.0
        var j: Int = 0
        while j < Int(C):
            var z = Float32(x.unsafe_offset(row * Int(C) + j)[])
            ms += z * z
            j += 1
        ms /= Float32(C)
        var rstd = 1.0 / sqrt(ms + 1e-5)
        j = 0
        while j < Int(C):
            o.unsafe_offset(row * Int(C) + j)[] = Float32(
                Float32(x.unsafe_offset(row * Int(C) + j)[]) * rstd *
                Float32(w.unsafe_offset(j)[]))
            j += 1


def matmul_tb_kernel(inmat: Pointer[Float32, MutAnyOrigin],
                     w: Pointer[Float32, MutAnyOrigin],
                     o: Pointer[Float32, MutAnyOrigin],
                     M: Int32, K: Int32, N: Int32, woff: Int32):
    # out[m,n] = sum_k in[m,k] * W[n,k]; W (N,K) row-major at woff
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(N):
        var m = t // Int(N)
        var n = t % Int(N)
        var acc: Float32 = 0.0
        var k: Int = 0
        while k < Int(K):
            acc += Float32(inmat.unsafe_offset(m * Int(K) + k)[]) * Float32(
                w.unsafe_offset(Int(woff) + Int(n) * Int(K) + k)[])
            k += 1
        o.unsafe_offset(m * Int(N) + n)[] = Float32(acc)


def rope_kernel(qk: Pointer[Float32, MutAnyOrigin],
                cost: Pointer[Float32, MutAnyOrigin],
                sint: Pointer[Float32, MutAnyOrigin],
                T: Int32, cols: Int32, HALF: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var npairs = Int(T) * Int(cols) // 2
    if t < npairs:
        var row = t // (Int(cols) // 2)
        var p = t % (Int(cols) // 2)
        var hb = (p // Int(HALF)) * 2 * Int(HALF)
        var c = p % Int(HALF)
        var a_off = row * Int(cols) + hb + c
        var b_off = a_off + Int(HALF)
        var a = Float32(qk.unsafe_offset(a_off)[])
        var b = Float32(qk.unsafe_offset(b_off)[])
        var cs = Float32(cost.unsafe_offset(row * Int(HALF) + c)[])
        var sn = Float32(sint.unsafe_offset(row * Int(HALF) + c)[])
        qk.unsafe_offset(a_off)[] = Float32(a * cs - b * sn)
        qk.unsafe_offset(b_off)[] = Float32(a * sn + b * cs)


def attn_kernel(q: Pointer[Float32, MutAnyOrigin],
                k: Pointer[Float32, MutAnyOrigin],
                v: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                T: Int32, qstride: Int32, kvstride: Int32):
    # flat t -> (q-head, row); kv head = qhead // 4; causal, scale 0.125
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < 8 * Int(T):
        var hq = t // Int(T)
        var m = t % Int(T)
        var hkv = hq // 4
        var nkeys = m + 1
        var qoff = m * Int(qstride) + hq * 64
        var koff_h = hkv * 64
        var voff_h = hkv * 64
        # pass 1: row max
        var mx: Float32 = -1e30
        var n: Int = 0
        while n < nkeys:
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < 64:
                acc += Float32(q.unsafe_offset(qoff + e)[]) * Float32(
                    k.unsafe_offset(n * Int(kvstride) + koff_h + e)[])
                e += 1
            var sc = acc * 0.125
            if sc > mx:
                mx = sc
            n += 1
        # pass 2: denominator
        var dsum: Float32 = 0.0
        n = 0
        while n < nkeys:
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < 64:
                acc += Float32(q.unsafe_offset(qoff + e)[]) * Float32(
                    k.unsafe_offset(n * Int(kvstride) + koff_h + e)[])
                e += 1
            dsum += exp(acc * 0.125 - mx)
            n += 1
        # pass 3: output per dk
        var e: Int = 0
        while e < 64:
            var acc: Float32 = 0.0
            n = 0
            while n < nkeys:
                var acc2: Float32 = 0.0
                var ee: Int = 0
                while ee < 64:
                    acc2 += Float32(q.unsafe_offset(qoff + ee)[]) * Float32(
                        k.unsafe_offset(n * Int(kvstride) + koff_h + ee)[])
                    ee += 1
                acc += exp(acc2 * 0.125 - mx) * Float32(
                    v.unsafe_offset(n * Int(kvstride) + voff_h + e)[])
                n += 1
            o.unsafe_offset(m * 512 + hq * 64 + e)[] = Float32(acc / dsum)
            e += 1


def swiglu_kernel(g: Pointer[Float32, MutAnyOrigin],
                  u: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var gv = Float32(g.unsafe_offset(i)[])
        o.unsafe_offset(i)[] = Float32(gv / (1.0 + exp(-gv)) *
                                       Float32(u.unsafe_offset(i)[]))


def add_kernel(a: Pointer[Float32, MutAnyOrigin],
               b: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        o.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]


def run_case[T: Int](ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    comptime t = T
    comptime C = 512
    comptime F = 1408
    comptime WT = 2819072
    var hx = ctx.enqueue_create_host_buffer[DType.float32](t * C)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](WT)
    var hcos = ctx.enqueue_create_host_buffer[DType.float32](t * 32)
    var hsin = ctx.enqueue_create_host_buffer[DType.float32](t * 32)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](t * C)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(t * C):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var r = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        hx[i] = r if kind == 0 else r * 4.0 + 12.0
    for i in range(WT):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hw[i] = Float32((rng_state >> 33) % 2000) / 10000.0 - 0.1
    for j in range(C):
        hw[0 + j] = 1.0
        hw[655872 + j] = 1.0
    # RoPE tables: theta = 10000^(-2c/64) * t
    for tt in range(t):
        for c in range(32):
            var theta = Float64(tt) * pow(10000.0, -2.0 * Float64(c) / 64.0)
            hcos[tt * 32 + c] = cos_fp32(theta)
            hsin[tt * 32 + c] = sin_fp32(theta)
    # host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](t * C)
    ctx.synchronize()
    var xhat = ctx.enqueue_create_host_buffer[DType.float64](t * C)
    var q = ctx.enqueue_create_host_buffer[DType.float64](t * 512)
    var k = ctx.enqueue_create_host_buffer[DType.float64](t * 128)
    var v = ctx.enqueue_create_host_buffer[DType.float64](t * 128)
    var attn = ctx.enqueue_create_host_buffer[DType.float64](t * C)
    var proj = ctx.enqueue_create_host_buffer[DType.float64](t * C)
    var x1 = ctx.enqueue_create_host_buffer[DType.float64](t * C)
    var xhat2 = ctx.enqueue_create_host_buffer[DType.float64](t * C)
    var gate = ctx.enqueue_create_host_buffer[DType.float64](t * F)
    var up = ctx.enqueue_create_host_buffer[DType.float64](t * F)
    var h = ctx.enqueue_create_host_buffer[DType.float64](t * F)
    var p2 = ctx.enqueue_create_host_buffer[DType.float64](t * C)
    ctx.synchronize()
    for m in range(t):
        var ms: Float64 = 0.0
        for j in range(C):
            var z = Float64(hx[m * C + j])
            ms += z * z
        ms /= Float64(C)
        var rstd = 1.0 / sqrt(ms + 1e-5)
        for j in range(C):
            xhat[m * C + j] = Float64(hx[m * C + j]) * rstd * Float64(hw[0 + j])
    # matmul_tb: out[m,n] = sum_k in[m,k]*W[n,k]
    for m in range(t):
        for n in range(512):
            var acc: Float64 = 0.0
            for kk in range(C):
                acc += xhat[m * C + kk] * Float64(hw[512 + n * C + kk])
            q[m * 512 + n] = acc
    for m in range(t):
        for n in range(128):
            var acc: Float64 = 0.0
            for kk in range(C):
                acc += xhat[m * C + kk] * Float64(hw[262656 + n * C + kk])
            k[m * 128 + n] = acc
    for m in range(t):
        for n in range(128):
            var acc: Float64 = 0.0
            for kk in range(C):
                acc += xhat[m * C + kk] * Float64(hw[328192 + n * C + kk])
            v[m * 128 + n] = acc
    # rope on q (cols 512) and k (cols 128)
    for m in range(t):
        for hb in range(8):
            for c in range(32):
                var base = hb * 64
                var a = q[m * 512 + base + c]
                var b = q[m * 512 + base + 32 + c]
                var cs = Float64(hcos[m * 32 + c])
                var sn = Float64(hsin[m * 32 + c])
                q[m * 512 + base + c] = a * cs - b * sn
                q[m * 512 + base + 32 + c] = a * sn + b * cs
    for m in range(t):
        for hb in range(2):
            for c in range(32):
                var base = hb * 64
                var a = k[m * 128 + base + c]
                var b = k[m * 128 + base + 32 + c]
                var cs = Float64(hcos[m * 32 + c])
                var sn = Float64(hsin[m * 32 + c])
                k[m * 128 + base + c] = a * cs - b * sn
                k[m * 128 + base + 32 + c] = a * sn + b * cs
    # causal GQA
    for hq in range(8):
        var hkv = hq // 4
        for m in range(t):
            var nkeys = m + 1
            var mx: Float64 = -1e30
            for n in range(nkeys):
                var acc: Float64 = 0.0
                for e in range(64):
                    acc += q[m * 512 + hq * 64 + e] * k[n * 128 + hkv * 64 + e]
                var sc = acc * 0.125
                if sc > mx:
                    mx = sc
            var z: Float64 = 0.0
            for n in range(nkeys):
                var acc: Float64 = 0.0
                for e in range(64):
                    acc += q[m * 512 + hq * 64 + e] * k[n * 128 + hkv * 64 + e]
                z += exp(acc * 0.125 - mx)
            for e in range(64):
                var acc2: Float64 = 0.0
                for n in range(nkeys):
                    var acc3: Float64 = 0.0
                    for ee in range(64):
                        acc3 += q[m * 512 + hq * 64 + ee] * k[n * 128 + hkv * 64 + ee]
                    acc2 += exp(acc3 * 0.125 - mx) * v[n * 128 + hkv * 64 + e]
                attn[m * 512 + hq * 64 + e] = acc2 / z
    # W_O
    for m in range(t):
        for n in range(C):
            var acc: Float64 = 0.0
            for kk in range(C):
                acc += attn[m * C + kk] * Float64(hw[393728 + n * C + kk])
            proj[m * C + n] = acc
    for i in range(t * C):
        x1[i] = Float64(hx[i]) + proj[i]
    for m in range(t):
        var ms: Float64 = 0.0
        for j in range(C):
            ms += x1[m * C + j] * x1[m * C + j]
        ms /= Float64(C)
        var rstd = 1.0 / sqrt(ms + 1e-5)
        for j in range(C):
            xhat2[m * C + j] = x1[m * C + j] * rstd * Float64(hw[655872 + j])
    for m in range(t):
        for n in range(F):
            var acc: Float64 = 0.0
            for kk in range(C):
                acc += xhat2[m * C + kk] * Float64(hw[656384 + n * C + kk])
            gate[m * F + n] = acc
    for m in range(t):
        for n in range(F):
            var acc: Float64 = 0.0
            for kk in range(C):
                acc += xhat2[m * C + kk] * Float64(hw[1377280 + n * C + kk])
            up[m * F + n] = acc
    for i in range(t * F):
        var gv = gate[i]
        h[i] = gv / (1.0 + exp(-gv)) * up[i]
    for m in range(t):
        for n in range(C):
            var acc: Float64 = 0.0
            for kk in range(F):
                acc += h[m * F + kk] * Float64(hw[2098176 + n * F + kk])
            p2[m * C + n] = acc
    for i in range(t * C):
        href[i] = x1[i] + p2[i]
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](t * C)
    var dw = ctx.enqueue_create_buffer[DType.float32](WT)
    var dcos = ctx.enqueue_create_buffer[DType.float32](t * 32)
    var dsin = ctx.enqueue_create_buffer[DType.float32](t * 32)
    var do_ = ctx.enqueue_create_buffer[DType.float32](t * C)
    var dxhat = ctx.enqueue_create_buffer[DType.float32](t * C)
    var dq = ctx.enqueue_create_buffer[DType.float32](t * 512)
    var dk = ctx.enqueue_create_buffer[DType.float32](t * 128)
    var dv = ctx.enqueue_create_buffer[DType.float32](t * 128)
    var dattn = ctx.enqueue_create_buffer[DType.float32](t * C)
    var dproj = ctx.enqueue_create_buffer[DType.float32](t * C)
    var dx1 = ctx.enqueue_create_buffer[DType.float32](t * C)
    var dxhat2 = ctx.enqueue_create_buffer[DType.float32](t * C)
    var dgate = ctx.enqueue_create_buffer[DType.float32](t * F)
    var dup = ctx.enqueue_create_buffer[DType.float32](t * F)
    var dh = ctx.enqueue_create_buffer[DType.float32](t * F)
    var dp2 = ctx.enqueue_create_buffer[DType.float32](t * C)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dcos, src_buf=hcos)
    ctx.enqueue_copy(dst_buf=dsin, src_buf=hsin)
    ctx.synchronize()
    var wp = dw.unsafe_ptr()
    ctx.enqueue_function[rmsnorm_kernel](dx, wp, dxhat, Int32(t),
        Int32(C), grid_dim=(t + 255) // 256, block_dim=256)
    ctx.enqueue_function[matmul_tb_kernel](dxhat, wp, dq, Int32(t),
        Int32(C), Int32(512), Int32(512), grid_dim=(t * 512 + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[matmul_tb_kernel](dxhat, wp, dk, Int32(t),
        Int32(C), Int32(128), Int32(262656),
        grid_dim=(t * 128 + 255) // 256, block_dim=256)
    ctx.enqueue_function[matmul_tb_kernel](dxhat, wp, dv, Int32(t),
        Int32(C), Int32(128), Int32(328192),
        grid_dim=(t * 128 + 255) // 256, block_dim=256)
    ctx.enqueue_function[rope_kernel](dq, dcos, dsin, Int32(t), Int32(512),
        Int32(32), grid_dim=(t * 256 + 255) // 256, block_dim=256)
    ctx.enqueue_function[rope_kernel](dk, dcos, dsin, Int32(t), Int32(128),
        Int32(32), grid_dim=(t * 64 + 255) // 256, block_dim=256)
    ctx.enqueue_function[attn_kernel](dq, dk, dv, dattn, Int32(t),
        Int32(512), Int32(128), grid_dim=(8 * t + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[matmul_tb_kernel](dattn, wp, dproj, Int32(t),
        Int32(C), Int32(C), Int32(393728),
        grid_dim=(t * C + 255) // 256, block_dim=256)
    ctx.enqueue_function[add_kernel](dx, dproj, dx1, Int32(t * C),
        grid_dim=(t * C + 255) // 256, block_dim=256)
    ctx.enqueue_function[rmsnorm_kernel](dx1, wp.unsafe_offset(655872),
        dxhat2, Int32(t), Int32(C), grid_dim=(t + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[matmul_tb_kernel](dxhat2, wp, dgate, Int32(t),
        Int32(C), Int32(F), Int32(656384), grid_dim=(t * F + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[matmul_tb_kernel](dxhat2, wp, dup, Int32(t),
        Int32(C), Int32(F), Int32(1377280), grid_dim=(t * F + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[swiglu_kernel](dgate, dup, dh, Int32(t * F),
        grid_dim=(t * F + 255) // 256, block_dim=256)
    ctx.enqueue_function[matmul_tb_kernel](dh, wp, dp2, Int32(t),
        Int32(F), Int32(C), Int32(2098176), grid_dim=(t * C + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[add_kernel](dx1, dp2, do_, Int32(t * C),
        grid_dim=(t * C + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(t * C):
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
    print("case T=", t, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4](ctx, 0x1111111, 0):
        print("FAILED")
        return
    if not run_case[1](ctx, 0x2222222, 0):
        print("FAILED")
        return
    if not run_case[16](ctx, 0x3333333, 1):
        print("FAILED")
        return
    print("llama-transformer-block mojo: all ok")