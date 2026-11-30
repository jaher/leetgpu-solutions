# DiT block (LeetGPU #116, hard) — Modular Mojo GPU kernels on the
# GB10. adaLN-Zero modulation from c, then LN -> 8-head bidirectional
# attention -> residual+gate -> LN -> MLP -> residual+gate. Weights
# packed (out, in) row-major at the statement offsets; kernels index
# w_ptr + OFF + row*in_dim + col (the Triton missing-offset lesson
# applied up front).
# Kernel pipeline (fp64 accumulation, fp32 I/O):
#   modrow: thread per (b, o) — SiLU(c)·W_ada[o] + b_ada[o]
#   ln: thread per (b, t) — fp64 mean/var, h = LN(x)*(1+alpha)+gamma
#   gemv: thread per (bt, n) — h@W^T + b (W_qkv, W_fc1 reuse)
#   attn: thread per (b, head, q-row) — 3-pass full-T softmax (#53
#     template), head slices of the packed qkv
#   projadd: attn@W_o^T + b_o; out = x + g_msa*proj
#   geluadd: GELU_tanh(f)@W_fc2^T + b_fc2; out = x1 + g_mlp*mlp
# Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx

comptime C = 512
comptime NH = 8
comptime HD = 64
comptime F = 2048
comptime OFF_ADA_B = 1572864
comptime OFF_QKV_W = 1575936
comptime OFF_QKV_B = 2362368
comptime OFF_O_W = 2363904
comptime OFF_O_B = 2626048
comptime OFF_F1_W = 2626560
comptime OFF_F1_B = 3675136
comptime OFF_F2_W = 3677184
comptime OFF_F2_B = 4725760


def modrow_kernel(c: Pointer[Float32, MutAnyOrigin],
                  w: Pointer[Float32, MutAnyOrigin],
                  mod: Pointer[Float32, MutAnyOrigin],
                  O: Int32, B: Int32):
    # thread per (b, o): mod[b, o] = SiLU(c[b])·W_ada[o] + b_ada[o]
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(B) * Int(O):
        var b = t // Int(O)
        var o = t % Int(O)
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < C:
            var cv = Float64(c.unsafe_offset(b * C + k)[])
            var silu = cv / (1.0 + exp(-cv))
            acc += silu * Float64(w.unsafe_offset(o * C + k)[])
            k += 1
        mod.unsafe_offset(t)[] = Float32(acc +
            Float64(w.unsafe_offset(OFF_ADA_B + o)[]))


def ln_kernel(x: Pointer[Float32, MutAnyOrigin],
              mod: Pointer[Float32, MutAnyOrigin],
              o: Pointer[Float32, MutAnyOrigin],
              off_alp: Int32, off_gam: Int32, T: Int32, BT: Int32):
    # thread per (b, t): h = LN(x)*(1+alpha)+gamma
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(BT):
        var b = t // Int(T)
        var mu: Float64 = 0.0
        var j: Int = 0
        while j < C:
            mu += Float64(x.unsafe_offset(t * C + j)[])
            j += 1
        mu /= Float64(C)
        var v2: Float64 = 0.0
        j = 0
        while j < C:
            var df = Float64(x.unsafe_offset(t * C + j)[]) - mu
            v2 += df * df
            j += 1
        var r = 1.0 / sqrt(v2 / Float64(C) + 1e-6)
        j = 0
        while j < C:
            var xv = (Float64(x.unsafe_offset(t * C + j)[]) - mu) * r
            var alp = Float64(mod.unsafe_offset(
                b * 6 * C + Int(off_alp) + j)[])
            var gam = Float64(mod.unsafe_offset(
                b * 6 * C + Int(off_gam) + j)[])
            o.unsafe_offset(t * C + j)[] = Float32(
                xv * (1.0 + alp) + gam)
            j += 1


def gemv_kernel(h: Pointer[Float32, MutAnyOrigin],
                w: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                w_off: Int32, b_off: Int32, N_OUT: Int32, IN: Int32,
                BT: Int32):
    # thread per (bt, n): o[bt, n] = Σ_k h[bt, k]·W[w_off + n*IN + k]
    # + b[b_off + n]
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(BT) * Int(N_OUT):
        var bt = t // Int(N_OUT)
        var n = t % Int(N_OUT)
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < Int(IN):
            acc += Float64(h.unsafe_offset(bt * Int(IN) + k)[]) * \
                Float64(w.unsafe_offset(Int(w_off) + n * Int(IN) + k)[])
            k += 1
        o.unsafe_offset(t)[] = Float32(acc +
            Float64(w.unsafe_offset(Int(b_off) + n)[]))


def attn_kernel(qkv: Pointer[Float32, MutAnyOrigin],
                o: Pointer[Float32, MutAnyOrigin],
                T: Int32, BT: Int32):
    # thread per (bt, head): 3-pass full-T softmax over 64-wide slices
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(BT) * NH:
        var bt = t // NH
        var h = t % NH
        var b = bt // Int(T)
        var tq = bt % Int(T)
        var off = h * HD
        var qrow = bt * (3 * C) + off
        var mx: Float64 = -1e30
        var n: Int = 0
        while n < Int(T):
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < HD:
                acc += Float64(qkv.unsafe_offset(qrow + e)[]) * \
                    Float64(qkv.unsafe_offset(
                        (b * Int(T) + n) * (3 * C) + C + off + e)[])
                e += 1
            var sc = acc * 0.125
            if sc > mx:
                mx = sc
            n += 1
        var z: Float64 = 0.0
        n = 0
        while n < Int(T):
            var acc: Float64 = 0.0
            var e: Int = 0
            while e < HD:
                acc += Float64(qkv.unsafe_offset(qrow + e)[]) * \
                    Float64(qkv.unsafe_offset(
                        (b * Int(T) + n) * (3 * C) + C + off + e)[])
                e += 1
            z += exp(acc * 0.125 - mx)
            n += 1
        var e2: Int = 0
        while e2 < HD:
            var acc: Float64 = 0.0
            n = 0
            while n < Int(T):
                var acc2: Float64 = 0.0
                var e: Int = 0
                while e < HD:
                    acc2 += Float64(qkv.unsafe_offset(qrow + e)[]) * \
                        Float64(qkv.unsafe_offset(
                            (b * Int(T) + n) * (3 * C) + C + off + e)[])
                    e += 1
                acc += exp(acc2 * 0.125 - mx) * Float64(qkv.unsafe_offset(
                    (b * Int(T) + n) * (3 * C) + 2 * C + off + e2)[])
                n += 1
            o.unsafe_offset(bt * C + off + e2)[] = Float32(acc / z)
            e2 += 1


def projadd_kernel(attn: Pointer[Float32, MutAnyOrigin],
                   w: Pointer[Float32, MutAnyOrigin],
                   x: Pointer[Float32, MutAnyOrigin],
                   mod: Pointer[Float32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   T: Int32, BT: Int32):
    # thread per (bt, n): out = x + g_msa·(attn@W_o^T + b_o)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(BT) * C:
        var bt = t // C
        var n = t % C
        var b = bt // Int(T)
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < C:
            acc += Float64(attn.unsafe_offset(bt * C + k)[]) * \
                Float64(w.unsafe_offset(OFF_O_W + n * C + k)[])
            k += 1
        acc += Float64(w.unsafe_offset(OFF_O_B + n)[])
        var gm = Float64(mod.unsafe_offset(b * 6 * C + 2 * C + n)[])
        var xv = Float64(x.unsafe_offset(t)[])
        o.unsafe_offset(t)[] = Float32(xv + gm * acc)


def geluadd_kernel(fcn: Pointer[Float32, MutAnyOrigin],
                   w: Pointer[Float32, MutAnyOrigin],
                   x: Pointer[Float32, MutAnyOrigin],
                   mod: Pointer[Float32, MutAnyOrigin],
                   o: Pointer[Float32, MutAnyOrigin],
                   T: Int32, BT: Int32):
    # thread per (bt, n): GELU_tanh(f)·W_fc2 + b_fc2; out = x1 + g_mlp*·
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(BT) * C:
        var bt = t // C
        var n = t % C
        var b = bt // Int(T)
        var acc: Float64 = 0.0
        var k: Int = 0
        while k < F:
            var fv = Float64(fcn.unsafe_offset(bt * F + k)[])
            var inner = 0.7978845608028654 * (fv + 0.044715 * fv * fv * fv)
            var g = 0.5 * fv * (2.0 / (1.0 + exp(-2.0 * inner)))
            acc += g * Float64(w.unsafe_offset(
                OFF_F2_W + n * F + k)[])
            k += 1
        acc += Float64(w.unsafe_offset(OFF_F2_B + n)[])
        var gm = Float64(mod.unsafe_offset(b * 6 * C + 5 * C + n)[])
        var xv = Float64(x.unsafe_offset(t)[])
        o.unsafe_offset(t)[] = Float32(xv + gm * acc)


def run_case[Bn: Int, Tn: Int](ctx: DeviceContext, seed: UInt64) raises -> Bool:
    comptime b_n = Bn
    comptime t_n = Tn
    comptime bt = b_n * t_n
    comptime wt = 4726272
    var hx = ctx.enqueue_create_host_buffer[DType.float32](bt * C)
    var hc = ctx.enqueue_create_host_buffer[DType.float32](b_n * C)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](wt)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](bt * C)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(bt * C):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(b_n * C):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hc[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    for i in range(wt):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hw[i] = Float32((rng_state >> 33) % 1000) / 10000.0 - 0.05
    # fp64 host reference (same chain as the spec)
    var rmod = ctx.enqueue_create_host_buffer[DType.float64](b_n * 6 * C)
    var rh = ctx.enqueue_create_host_buffer[DType.float64](bt * C)
    var rqkv = ctx.enqueue_create_host_buffer[DType.float64](bt * 3 * C)
    var rattn = ctx.enqueue_create_host_buffer[DType.float64](bt * C)
    var rx1 = ctx.enqueue_create_host_buffer[DType.float64](bt * C)
    var rh2 = ctx.enqueue_create_host_buffer[DType.float64](bt * C)
    var rfcn = ctx.enqueue_create_host_buffer[DType.float64](bt * F)
    var rref = ctx.enqueue_create_host_buffer[DType.float64](bt * C)
    ctx.synchronize()
    for b in range(b_n):
        for o in range(6 * C):
            var acc: Float64 = 0.0
            for k in range(C):
                var cv = Float64(hc[b * C + k])
                var silu = cv / (1.0 + exp(-cv))
                acc += silu * Float64(hw[o * C + k])
            rmod[b * 6 * C + o] = acc + Float64(hw[OFF_ADA_B + o])
    for bt_i in range(bt):
        var b = bt_i // t_n
        var mu: Float64 = 0.0
        for j in range(C):
            mu += Float64(hx[bt_i * C + j])
        mu /= Float64(C)
        var v2: Float64 = 0.0
        for j in range(C):
            var df = Float64(hx[bt_i * C + j]) - mu
            v2 += df * df
        var r = 1.0 / sqrt(v2 / Float64(C) + 1e-6)
        for j in range(C):
            var xv = (Float64(hx[bt_i * C + j]) - mu) * r
            rh[bt_i * C + j] = xv * (1.0 + rmod[b * 6 * C + C + j]) + \
                rmod[b * 6 * C + j]
    for bt_i in range(bt):
        for n in range(3 * C):
            var acc: Float64 = 0.0
            for k in range(C):
                acc += rh[bt_i * C + k] * Float64(hw[OFF_QKV_W + n * C + k])
            rqkv[bt_i * 3 * C + n] = acc + Float64(hw[OFF_QKV_B + n])
    for bt_i in range(bt):
        var b = bt_i // t_n
        var tq = bt_i % t_n
        for h in range(NH):
            var off = h * HD
            var mx: Float64 = -1e30
            for n in range(t_n):
                var acc: Float64 = 0.0
                for e in range(HD):
                    acc += rqkv[bt_i * 3 * C + off + e] * \
                        rqkv[(b * t_n + n) * 3 * C + C + off + e]
                var sc = acc * 0.125
                if sc > mx:
                    mx = sc
            var z: Float64 = 0.0
            for n in range(t_n):
                var acc: Float64 = 0.0
                for e in range(HD):
                    acc += rqkv[bt_i * 3 * C + off + e] * \
                        rqkv[(b * t_n + n) * 3 * C + C + off + e]
                z += exp(acc * 0.125 - mx)
            for e in range(HD):
                var acc: Float64 = 0.0
                for n in range(t_n):
                    var acc2: Float64 = 0.0
                    for e2 in range(HD):
                        acc2 += rqkv[bt_i * 3 * C + off + e2] * \
                            rqkv[(b * t_n + n) * 3 * C + C + off + e2]
                    acc += exp(acc2 * 0.125 - mx) * \
                        rqkv[(b * t_n + n) * 3 * C + 2 * C + off + e]
                rattn[bt_i * C + off + e] = acc / z
    for bt_i in range(bt):
        var b = bt_i // t_n
        for n in range(C):
            var acc: Float64 = 0.0
            for k in range(C):
                acc += rattn[bt_i * C + k] * Float64(hw[OFF_O_W + n * C + k])
            acc += Float64(hw[OFF_O_B + n])
            rx1[bt_i * C + n] = Float64(hx[bt_i * C + n]) + \
                rmod[b * 6 * C + 2 * C + n] * acc
    for bt_i in range(bt):
        var b = bt_i // t_n
        var mu: Float64 = 0.0
        for j in range(C):
            mu += rx1[bt_i * C + j]
        mu /= Float64(C)
        var v2: Float64 = 0.0
        for j in range(C):
            var df = rx1[bt_i * C + j] - mu
            v2 += df * df
        var r = 1.0 / sqrt(v2 / Float64(C) + 1e-6)
        for j in range(C):
            var xv = (rx1[bt_i * C + j] - mu) * r
            rh2[bt_i * C + j] = xv * (1.0 + rmod[b * 6 * C + 4 * C + j]) + \
                rmod[b * 6 * C + 3 * C + j]
    for bt_i in range(bt):
        for n in range(F):
            var acc: Float64 = 0.0
            for k in range(C):
                acc += rh2[bt_i * C + k] * Float64(hw[OFF_F1_W + n * C + k])
            rfcn[bt_i * F + n] = acc + Float64(hw[OFF_F1_B + n])
    for bt_i in range(bt):
        var b = bt_i // t_n
        for n in range(C):
            var acc: Float64 = 0.0
            for k in range(F):
                var fv = rfcn[bt_i * F + k]
                var inner = 0.7978845608028654 * (fv + 0.044715 * fv * fv * fv)
                var g = 0.5 * fv * (2.0 / (1.0 + exp(-2.0 * inner)))
                acc += g * Float64(hw[OFF_F2_W + n * F + k])
            acc += Float64(hw[OFF_F2_B + n])
            rref[bt_i * C + n] = rx1[bt_i * C + n] + \
                rmod[b * 6 * C + 5 * C + n] * acc
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](bt * C)
    var dc = ctx.enqueue_create_buffer[DType.float32](b_n * C)
    var dw = ctx.enqueue_create_buffer[DType.float32](wt)
    var do_ = ctx.enqueue_create_buffer[DType.float32](bt * C)
    var dmod = ctx.enqueue_create_buffer[DType.float32](b_n * 6 * C)
    var dh = ctx.enqueue_create_buffer[DType.float32](bt * C)
    var dqkv = ctx.enqueue_create_buffer[DType.float32](bt * 3 * C)
    var dattn = ctx.enqueue_create_buffer[DType.float32](bt * C)
    var dx1 = ctx.enqueue_create_buffer[DType.float32](bt * C)
    var dh2 = ctx.enqueue_create_buffer[DType.float32](bt * C)
    var dfcn = ctx.enqueue_create_buffer[DType.float32](bt * F)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dc, src_buf=hc)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.synchronize()
    ctx.enqueue_function[modrow_kernel](dc, dw, dmod, Int32(6 * C),
        Int32(b_n), grid_dim=(b_n * 6 * C + 255) // 256, block_dim=256)
    ctx.enqueue_function[ln_kernel](dx, dmod, dh, Int32(C), Int32(0),
        Int32(t_n), Int32(bt), grid_dim=(bt + 255) // 256, block_dim=256)
    ctx.enqueue_function[gemv_kernel](dh, dw, dqkv, Int32(OFF_QKV_W),
        Int32(OFF_QKV_B), Int32(3 * C), Int32(C), Int32(bt),
        grid_dim=(bt * 3 * C + 255) // 256, block_dim=256)
    ctx.enqueue_function[attn_kernel](dqkv, dattn, Int32(t_n), Int32(bt),
        grid_dim=(bt * NH + 255) // 256, block_dim=256)
    ctx.enqueue_function[projadd_kernel](dattn, dw, dx, dmod, dx1,
        Int32(t_n), Int32(bt), grid_dim=(bt * C + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[ln_kernel](dx1, dmod, dh2, Int32(4 * C),
        Int32(3 * C), Int32(t_n), Int32(bt), grid_dim=(bt + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[gemv_kernel](dh2, dw, dfcn, Int32(OFF_F1_W),
        Int32(OFF_F1_B), Int32(F), Int32(C), Int32(bt),
        grid_dim=(bt * F + 255) // 256, block_dim=256)
    ctx.enqueue_function[geluadd_kernel](dfcn, dw, dx1, dmod, do_,
        Int32(t_n), Int32(bt), grid_dim=(bt * C + 255) // 256,
        block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(bt * C):
        var got = Float64(ho[i])
        var want = rref[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 2e-3 + 2e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", b_n, " T=", t_n, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 4](ctx, 0x116116116):
        print("FAILED")
        return
    if not run_case[1, 1](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[2, 64](ctx, 0x3333333):
        print("FAILED")
        return
    print("dit-block mojo: all ok")
