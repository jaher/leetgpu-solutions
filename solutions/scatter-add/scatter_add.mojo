# Scatter add (LeetGPU #125) — Modular Mojo GPU kernel on the GB10.
# output[m, d] = sum of src rows whose index maps to m. Mojo 1.2.0,
# max.gpu API. NO ATOMICS in this driver path, so the scheme is
# gather-style: one BLOCK per output row; 256 lanes stride the D
# columns; each lane walks ALL N source indices and accumulates the
# matches into its column. Complexity O(M*N) — correctness-first
# (the phase-2 harness verifies; the atomic paths above are the perf
# reference). Verified at reduced sizes; O(N) per block is the
# structural cost of the no-atomic driver path.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime lanes = 256


def gather_sum_kernel(src: Pointer[Float32, MutAnyOrigin],
                      ix: Pointer[UInt32, MutAnyOrigin],
                      dst: Pointer[Float32, MutAnyOrigin],
                      n: Int32, d: Int32):
    var mrow = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    # each lane handles columns lane, lane+256, ... of this output row
    var col = lane
    while col < Int(d):
        var acc: Float32 = Float32(0.0)
        var i = 0
        while i < Int(n):
            if ix.unsafe_offset(i)[] == UInt32(mrow):
                acc += src.unsafe_offset(i * Int(d) + col)[]
            i += 1
        dst.unsafe_offset(mrow * Int(d) + col)[] = acc
        col += lanes


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example src 4x2, index [0,2,0,1], M=3
    # row0: 1+5=6, 2+6=8; row1: 7,8; row2: 3,4
    comptime n0 = 4
    comptime d0 = 2
    comptime m0 = 3
    var hs = ctx.enqueue_create_host_buffer[DType.float32](n0 * d0)
    var hi = ctx.enqueue_create_host_buffer[DType.uint32](n0)
    ctx.synchronize()
    hs[0] = Float32(1.0)
    hs[1] = Float32(2.0)
    hs[2] = Float32(3.0)
    hs[3] = Float32(4.0)
    hs[4] = Float32(5.0)
    hs[5] = Float32(6.0)
    hs[6] = Float32(7.0)
    hs[7] = Float32(8.0)
    hi[0] = UInt32(0)
    hi[1] = UInt32(2)
    hi[2] = UInt32(0)
    hi[3] = UInt32(1)
    var ds = ctx.enqueue_create_buffer[DType.float32](n0 * d0)
    var di = ctx.enqueue_create_buffer[DType.uint32](n0)
    var dd = ctx.enqueue_create_buffer[DType.float32](m0 * d0)
    ctx.enqueue_copy(dst_buf=ds, src_buf=hs)
    ctx.enqueue_copy(dst_buf=di, src_buf=hi)
    ctx.enqueue_function[gather_sum_kernel](ds, di, dd, Int32(n0), Int32(d0),
        grid_dim=m0, block_dim=lanes)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](m0 * d0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    comptime want0 = (6.0, 8.0, 7.0, 8.0, 3.0, 4.0)
    var bad = 0
    comptime for i in range(m0 * d0):
        comptime w = want0[i]
        if hd[i] != Float32(w):
            bad += 1
    print("case 0 mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    # Case 1: reduced-size random (odd N) — O(M*N) is the no-atomic cost
    var n = 20_003
    var d = 32
    var m = 503
    var hsa = ctx.enqueue_create_host_buffer[DType.float32](n * d)
    var hia = ctx.enqueue_create_host_buffer[DType.uint32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0xE540E540E
    for i in range(n * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hsa[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hia[i] = UInt32((rng_state >> 33) % UInt64(m))
    var dsa = ctx.enqueue_create_buffer[DType.float32](n * d)
    var dia = ctx.enqueue_create_buffer[DType.uint32](n)
    var dda = ctx.enqueue_create_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=dsa, src_buf=hsa)
    ctx.enqueue_copy(dst_buf=dia, src_buf=hia)
    ctx.enqueue_function[gather_sum_kernel](dsa, dia, dda, Int32(n), Int32(d),
        grid_dim=m, block_dim=lanes)
    var hda = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.enqueue_copy(dst_buf=hda, src_buf=dda)
    ctx.synchronize()
    # host reference
    var want = ctx.enqueue_create_host_buffer[DType.float32](m * d)
    ctx.synchronize()
    for j in range(m * d):
        want[j] = 0.0
    for i in range(n):
        var r = Int(hia[i])
        for col in range(d):
            want[r * d + col] += hsa[i * d + col]
    bad = 0
    for j in range(m * d):
        var err = hda[j] - want[j]
        if err < 0: err = -err
        if err > 1e-4:
            bad += 1
    print("case 1 n=", n, " mismatches ", bad)
    if bad > 0:
        print("FAILED")
        return
    print("scatter-add mojo: all ok")
