# Vision Transformer Patch Embedding (LeetGPU #118, medium) — Modular
# Mojo GPU kernels on the GB10. Patch embed stem: token[b][n][d] =
# bias[d] + Σ_{c,i,j} images[b,c,py*P+i,px*P+j]·patch_weight[d,c,i,j];
# output row 0 = cls_token + pos_embed[0], row n+1 = token + pos[n+1].
# Two kernels:
#   cls_kernel: thread per (b, d) — row 0 of every batch.
#   patch_kernel: thread per (b, n, d) — fp64 fold over (C, P, P)
#     with the image gather (py*P+i, px*P+j) and the row-major
#     patch_weight[d, c, i, j] index math, then + bias + pos[n+1].
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def cls_kernel(cls: Pointer[Float32, MutAnyOrigin],
               pos: Pointer[Float32, MutAnyOrigin],
               o: Pointer[Float32, MutAnyOrigin],
               N1: Int32, D: Int32, B: Int32):
    # thread per (b, d): o[b, 0, d] = cls[d] + pos[0, d]
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(B) * Int(D):
        var b = t // Int(D)
        var d = t % Int(D)
        o.unsafe_offset(b * Int(N1) * Int(D) + d)[] = \
            cls.unsafe_offset(d)[] + pos.unsafe_offset(d)[]


def patch_kernel(img: Pointer[Float32, MutAnyOrigin],
                 w: Pointer[Float32, MutAnyOrigin],
                 bias: Pointer[Float32, MutAnyOrigin],
                 pos: Pointer[Float32, MutAnyOrigin],
                 o: Pointer[Float32, MutAnyOrigin],
                 C: Int32, H: Int32, W: Int32, P: Int32,
                 GW: Int32, N1: Int32, D: Int32, B: Int32):
    # thread per (b, n, d): token + pos[n+1]; flat over B * N * D
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var N = Int(N1) - 1
    if t < Int(B) * N * Int(D):
        var b = t // (N * Int(D))
        var rem = t % (N * Int(D))
        var n = rem // Int(D)
        var d = rem % Int(D)
        var py = n // Int(GW)
        var px = n % Int(GW)
        var acc: Float32 = 0.0
        var c: Int = 0
        while c < Int(C):
            var i: Int = 0
            while i < Int(P):
                var j: Int = 0
                while j < Int(P):
                    var iv = Float32(img.unsafe_offset(
                        ((b * Int(C) + c) * Int(H) + py * Int(P) + i) *
                        Int(W) + px * Int(P) + j)[])
                    var wv = Float32(w.unsafe_offset(
                        d * Int(C) * Int(P) * Int(P) +
                        (c * Int(P) + i) * Int(P) + j)[])
                    acc += iv * wv
                    j += 1
                i += 1
            c += 1
        var v = acc + Float32(bias.unsafe_offset(d)[]) + \
            Float32(pos.unsafe_offset((n + 1) * Int(D) + d)[])
        o.unsafe_offset((b * Int(N1) + n + 1) * Int(D) + d)[] = Float32(v)


def run_case[B: Int, C: Int, H: Int, W: Int, P: Int, D: Int](
        ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random
    comptime b_n = B
    comptime c_n = C
    comptime h_n = H
    comptime w_n = W
    comptime p_n = P
    comptime d_n = D
    comptime gh = h_n // p_n
    comptime gw = w_n // p_n
    comptime n = gh * gw
    var himg = ctx.enqueue_create_host_buffer[DType.float32](b_n * c_n * h_n * w_n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](d_n * c_n * p_n * p_n)
    var hbias = ctx.enqueue_create_host_buffer[DType.float32](d_n)
    var hcls = ctx.enqueue_create_host_buffer[DType.float32](d_n)
    var hpos = ctx.enqueue_create_host_buffer[DType.float32]((n + 1) * d_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](b_n * (n + 1) * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        for i in range(b_n * c_n * h_n * w_n):
            himg[i] = Float32(i + 1)
        for d in range(d_n):
            for c in range(c_n):
                for i in range(p_n):
                    for j in range(p_n):
                        hw[d * c_n * p_n * p_n + c * p_n * p_n + i * p_n + j] = \
                            1.0 if (d == 0 and c == 0 and i == 0 and j == 0) or \
                            (d == 1 and c == 0 and i == 1 and j == 1) else 0.0
        hbias[0] = 0.0
        hbias[1] = 0.0
        hcls[0] = 0.5
        hcls[1] = -0.5
        hpos[0] = 0.0
        hpos[1] = 0.0
        hpos[2] = 1.0
        hpos[3] = -1.0
        hpos[4] = 2.0
        hpos[5] = -2.0
        hpos[6] = 3.0
        hpos[7] = -3.0
        hpos[8] = 4.0
        hpos[9] = -4.0
    else:
        for i in range(b_n * c_n * h_n * w_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            himg[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(d_n * c_n * p_n * p_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hbias[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hcls[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range((n + 1) * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hpos[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](b_n * (n + 1) * d_n)
    ctx.synchronize()
    for b in range(b_n):
        for d in range(d_n):
            href[b * (n + 1) * d_n + d] = Float64(hcls[d]) + Float64(hpos[d])
        for py in range(gh):
            for px in range(gw):
                var nn = py * gw + px
                for d in range(d_n):
                    var acc: Float64 = 0.0
                    for c in range(c_n):
                        for i in range(p_n):
                            for j in range(p_n):
                                acc += Float64(himg[
                                    (b * c_n + c) * h_n * w_n +
                                    (py * p_n + i) * w_n + px * p_n + j]) * \
                                    Float64(hw[d * c_n * p_n * p_n +
                                               c * p_n * p_n + i * p_n + j])
                    href[b * (n + 1) * d_n + (nn + 1) * d_n + d] = \
                        acc + Float64(hbias[d]) + \
                        Float64(hpos[(nn + 1) * d_n + d])
    # device path
    var dimg = ctx.enqueue_create_buffer[DType.float32](b_n * c_n * h_n * w_n)
    var dw = ctx.enqueue_create_buffer[DType.float32](d_n * c_n * p_n * p_n)
    var dbias = ctx.enqueue_create_buffer[DType.float32](d_n)
    var dcls = ctx.enqueue_create_buffer[DType.float32](d_n)
    var dpos = ctx.enqueue_create_buffer[DType.float32]((n + 1) * d_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](b_n * (n + 1) * d_n)
    ctx.enqueue_copy(dst_buf=dimg, src_buf=himg)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=dbias, src_buf=hbias)
    ctx.enqueue_copy(dst_buf=dcls, src_buf=hcls)
    ctx.enqueue_copy(dst_buf=dpos, src_buf=hpos)
    ctx.synchronize()
    var tcls = b_n * d_n
    ctx.enqueue_function[cls_kernel](dcls, dpos, do_, Int32(n + 1),
        Int32(d_n), Int32(b_n), grid_dim=(tcls + 255) // 256,
        block_dim=256)
    var tpatch = b_n * n * d_n
    ctx.enqueue_function[patch_kernel](dimg, dw, dbias, dpos, do_,
        Int32(c_n), Int32(h_n), Int32(w_n), Int32(p_n), Int32(gw),
        Int32(n + 1), Int32(d_n), Int32(b_n),
        grid_dim=(tpatch + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(b_n * (n + 1) * d_n):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", b_n, " C=", c_n, " H=", h_n, " W=", w_n, " P=",
        p_n, " D=", d_n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1, 4, 4, 2, 2](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[1, 1, 2, 2, 1, 1](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[2, 2, 1, 1, 1, 4](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[4, 4, 32, 32, 8, 32](ctx, 0x3333333, 1):
        print("FAILED")
        return
    if not run_case[2, 3, 16, 16, 8, 256](ctx, 0x4444444, 1):
        print("FAILED")
        return
    print("vit-patch-embedding mojo: all ok")
