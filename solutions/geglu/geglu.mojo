# GeGLU (LeetGPU #65) — Modular Mojo GPU kernel on the GB10.
# out[i] = x1[i] * gelu(x2[i]); x1 = input[:N/2], x2 = input[N/2:].
# NOTE the gating side: the SECOND half gets the gelu (opposite of SwiGLU).
# Mojo 1.2.0, max.gpu API.
from std.math import ceildiv, erf
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def geglu_kernel(x: Pointer[Float32, MutAnyOrigin],
                 y: Pointer[Float32, MutAnyOrigin], half: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(half):
        var v = x.unsafe_offset(tid)[]
        var w = x.unsafe_offset(tid + Int(half))[]
        var g = 0.5 * w * (1.0 + erf(w * Float32(0.7071067811865476)))
        y.unsafe_offset(tid)[] = v * g


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1, 1] -> x1=1, x2=1, gelu(1)=0.8413447, out=0.8413447
    comptime n0 = 2
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(1.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dy = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[geglu_kernel](dx, dy, Int32(1),
        grid_dim=ceildiv(1, block_size), block_dim=block_size)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](1)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var w1 = Float64(1.0)
    var want = Float32(w1 * (0.5 * w1 * (1.0 + erf(w1 * Float64(0.7071067811865476)))))
    var worst = abs(hy[0] - want)
    print("case 0 ok (worst ", worst, ") got ", hy[0], " want ", want)
    if worst > 1e-4:
        print("FAILED")
        return
    # Case 1: large random (odd half count), [-100, 100]
    var half = 1_000_003
    var n = half * 2
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0xE53E53E53
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dd = ctx.enqueue_create_buffer[DType.float32](half)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[geglu_kernel](da, dd, Int32(half),
        grid_dim=ceildiv(half, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](half)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    worst = Float32(0)
    for i in range(half):
        var v = Float64(ha[i])
        var w = Float64(ha[i + half])
        var wnt = Float32(v * (0.5 * w * (1.0 + erf(w * Float64(0.7071067811865476)))))
        var err = hd[i] - wnt
        if err < 0: err = -err
        # allclose-style: err <= atol + rtol*|want| (upstream atol=rtol=1e-4).
        # The scaled-error metric divides by |want| and blows up in erf's
        # catastrophic-cancellation tail (gelu(x2) ~ 1e-8 fp64 but 0 in fp32)
        # where the absolute error is ~1e-6 — well under atol.
        if err > Float32(1e-4) + Float32(1e-4) * wnt:
            worst = err
    print("case 1 half=", half, " ok (worst violation ", worst, ")")
    if worst > 0:
        print("FAILED")
        return
    print("geglu mojo: all ok")
