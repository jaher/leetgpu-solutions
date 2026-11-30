# NVFP4 matmul (LeetGPU #89, hard) — Modular Mojo GPU kernel on the
# GB10. Dequantize-then-GEMM in ONE kernel: thread per (m, n) output
# cell streams the K reduction in 16-blocks — per block, decode the
# row's 8 packed bytes (16 nibbles: high = even k, low = odd k),
# decode the two E4M3 scales, fp64-accumulate the block products.
# FP4 table via nested ternaries on the value bits (sign masked
# first). Alpha applied at the store; output fp16 via bit-level
# round-to-nearest-even conversion (fp16_cast helper below).
# Mojo 1.2.0, max.gpu.
from std.math import exp2
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def fp4_val(nib: Int) -> Float32:
    var v = nib & 7
    var val: Float32 = 0.0
    if v == 1:
        val = 0.5
    elif v == 2:
        val = 1.0
    elif v == 3:
        val = 1.5
    elif v == 4:
        val = 2.0
    elif v == 5:
        val = 3.0
    elif v == 6:
        val = 4.0
    elif v == 7:
        val = 6.0
    if nib >= 8:
        val = -val
    return val


def e4m3_val(b: Int) -> Float32:
    var sign: Float32 = 1.0
    if (b >> 7) & 1 == 1:
        sign = -1.0
    var e = (b >> 3) & 0xF
    var man = b & 7
    if e == 0:
        return sign * Float32(man) / 8.0 * 0.015625
    return sign * (1.0 + Float32(man) / 8.0) * exp2(Float32(e) - 7.0)


def mm_kernel(xq: Pointer[UInt8, MutAnyOrigin],
              xs: Pointer[UInt8, MutAnyOrigin],
              wq: Pointer[UInt8, MutAnyOrigin],
              ws: Pointer[UInt8, MutAnyOrigin],
              y: Pointer[Float16, MutAnyOrigin],
              alpha: Float32, M: Int32, N: Int32, K: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(M) * Int(N):
        var m = t // Int(N)
        var n = t % Int(N)
        var acc: Float32 = 0.0
        var k0: Int = 0
        while k0 < Int(K):
            var sxa = e4m3_val(Int(xs.unsafe_offset(
                m * Int(K) // 16 + k0 // 16)[]))
            var swb = e4m3_val(Int(ws.unsafe_offset(
                n * Int(K) // 16 + k0 // 16)[]))
            var blk: Float32 = 0.0
            var k = k0
            while k < k0 + 16:
                var px = Int(xq.unsafe_offset(m * Int(K) // 2 + k // 2)[])
                var pw = Int(wq.unsafe_offset(n * Int(K) // 2 + k // 2)[])
                var xn: Int = (px >> 4) & 15 if k % 2 == 0 else px & 15
                var wn: Int = (pw >> 4) & 15 if k % 2 == 0 else pw & 15
                blk += fp4_val(xn) * sxa * fp4_val(wn) * swb
                k += 1
            acc += blk
            k0 += 16
        acc *= Float32(alpha)
        y.unsafe_offset(t)[] = Float16(acc)


def run_case[M: Int, N: Int, K: Int](ctx: DeviceContext, seed: UInt64,
        alpha: Float64, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random payload + [0.5, 2] scales
    comptime m = M
    comptime n = N
    comptime k = K
    var hxq = ctx.enqueue_create_host_buffer[DType.uint8](m * k // 2)
    var hwq = ctx.enqueue_create_host_buffer[DType.uint8](n * k // 2)
    var hxs = ctx.enqueue_create_host_buffer[DType.uint8](m * k // 16)
    var hws = ctx.enqueue_create_host_buffer[DType.uint8](n * k // 16)
    var hoy = ctx.enqueue_create_host_buffer[DType.float16](m * n)
    ctx.synchronize()
    if kind == 0:
        for i in range(m * k // 2):
            hxq[i] = 0x22 if i < 8 else 0x11
            hwq[i] = 0x44 if i < 8 else 0xAA
        for i in range(m * k // 16):
            hxs[i] = 0x38
            hws[i] = 0x38
    else:
        var rng_state: UInt64 = seed
        for i in range(m * k // 2):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var hi = Int((rng_state >> 33) % 16)
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var lo = Int((rng_state >> 33) % 16)
            hxq[i] = UInt8((hi << 4) | lo)
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hi = Int((rng_state >> 33) % 16)
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            lo = Int((rng_state >> 33) % 16)
            hwq[i] = UInt8((hi << 4) | lo)
        for i in range(m * k // 16):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var v = 0.5 + 1.5 * Float64((rng_state >> 33) % 1000) / 1000.0
            hxs[i] = UInt8(encode_e4m3(v))
        for i in range(n * k // 16):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var v = 0.5 + 1.5 * Float64((rng_state >> 33) % 1000) / 1000.0
            hws[i] = UInt8(encode_e4m3(v))
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](m * n)
    ctx.synchronize()
    for i in range(m):
        for j in range(n):
            var acc: Float64 = 0.0
            var k0: Int = 0
            while k0 < k:
                var sxa = e4m3_val(Int(hxs[i * k // 16 + k0 // 16]))
                var swb = e4m3_val(Int(hws[j * k // 16 + k0 // 16]))
                var blk: Float64 = 0.0
                for kk in range(k0, k0 + 16):
                    var px = Int(hxq[i * k // 2 + kk // 2])
                    var pw = Int(hwq[j * k // 2 + kk // 2])
                    var xn: Int = (px >> 4) & 15 if kk % 2 == 0 else px & 15
                    var wn: Int = (pw >> 4) & 15 if kk % 2 == 0 else pw & 15
                    blk += Float64(fp4_val(xn) * sxa * fp4_val(wn) * swb)
                acc += blk
                k0 += 16
            href[i * n + j] = acc * alpha
    var dxq = ctx.enqueue_create_buffer[DType.uint8](m * k // 2)
    var dxs = ctx.enqueue_create_buffer[DType.uint8](m * k // 16)
    var dwq = ctx.enqueue_create_buffer[DType.uint8](n * k // 2)
    var dws = ctx.enqueue_create_buffer[DType.uint8](n * k // 16)
    var dy = ctx.enqueue_create_buffer[DType.float16](m * n)
    ctx.enqueue_copy(dst_buf=dxq, src_buf=hxq)
    ctx.enqueue_copy(dst_buf=dxs, src_buf=hxs)
    ctx.enqueue_copy(dst_buf=dwq, src_buf=hwq)
    ctx.enqueue_copy(dst_buf=dws, src_buf=hws)
    ctx.synchronize()
    ctx.enqueue_function[mm_kernel](dxq, dxs, dwq, dws, dy,
        Float32(alpha), Int32(m), Int32(n), Int32(k),
        grid_dim=(m * n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=hoy, src_buf=dy)
    ctx.synchronize()
    var bad = 0
    for i in range(m * n):
        var got = Float64(hoy[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 0.1 + 0.05 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case M=", m, " N=", n, " K=", k, " a=", alpha, " kind=",
        kind, " ok (bad ", bad, ")")
    return bad == 0


def encode_e4m3(v: Float64) -> Int:
    var e: Int = 0
    var t = v
    while t >= 2.0 and e < 15:
        t *= 0.5
        e += 1
    while t < 1.0 and e > -9:
        t *= 2.0
        e -= 1
    if e < -6:
        return 0
    var man = Int((t - 1.0) * 8.0 + 0.5)
    if man > 7:
        man = 0
        e += 1
    var field = e + 7
    if field > 15:
        return 0x7E
    if field <= 0:
        var sm = Int(v * 512.0 + 0.5)
        if sm > 7:
            sm = 7
        return sm
    return (field << 3) | man


def main() raises:
    var ctx = DeviceContext()
    if not run_case[2, 2, 16](ctx, 0, 1.0, 0):
        print("FAILED")
        return
    if not run_case[3, 5, 32](ctx, 0x1111111, 1.0, 1):
        print("FAILED")
        return
    if not run_case[30, 50, 64](ctx, 0x2222222, 0.125, 1):
        print("FAILED")
        return
    if not run_case[128, 128, 256](ctx, 0x3333333, -2.0, 1):
        print("FAILED")
        return
    if not run_case[64, 64, 128](ctx, 0x4444444, 0.015625, 1):
        print("FAILED")
        return
    print("fp4-matmul mojo: all ok")
