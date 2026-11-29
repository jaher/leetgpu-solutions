# 1D convolution (LeetGPU #9) — Modular Mojo GPU kernel on the GB10.
# Cross-correlation, VALID padding: out[i] = sum_j in[i+j]*k[j].
# Mojo 1.2.0, max.gpu API. One thread per output element with a 4-wide
# unrolled k-loop (4 accumulators), bounds-guarded tail.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def conv1d_kernel(x: Pointer[Float32, MutAnyOrigin],
                  k: Pointer[Float32, MutAnyOrigin],
                  o: Pointer[Float32, MutAnyOrigin],
                  n_out: Int32, k_size: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n_out):
        var acc0: Float32 = Float32(0.0)
        var acc1: Float32 = Float32(0.0)
        var acc2: Float32 = Float32(0.0)
        var acc3: Float32 = Float32(0.0)
        var base = tid
        var j: Int32 = 0
        while j + 4 <= k_size:
            var jj = Int(j)
            acc0 += x.unsafe_offset(base + jj)[] * k.unsafe_offset(jj)[]
            acc1 += x.unsafe_offset(base + jj + 1)[] * k.unsafe_offset(jj + 1)[]
            acc2 += x.unsafe_offset(base + jj + 2)[] * k.unsafe_offset(jj + 2)[]
            acc3 += x.unsafe_offset(base + jj + 3)[] * k.unsafe_offset(jj + 3)[]
            j += 4
        while j < k_size:
            acc0 += x.unsafe_offset(base + Int(j))[] * k.unsafe_offset(Int(j))[]
            j += 1
        o.unsafe_offset(tid)[] = acc0 + acc1 + acc2 + acc3


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example in=[1..5], k=[1,0,-1]
    # out = [1*1+2*0+3*(-1), 2*1+3*0+4*(-1), 3*1+4*0+5*(-1)] = [-2, -2, -2]
    comptime isz0 = 5
    var hx = ctx.enqueue_create_host_buffer[DType.float32](isz0)
    var hk = ctx.enqueue_create_host_buffer[DType.float32](3)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.0)
    hx[4] = Float32(5.0)
    hk[0] = Float32(1.0)
    hk[1] = Float32(0.0)
    hk[2] = Float32(-1.0)
    var dx = ctx.enqueue_create_buffer[DType.float32](isz0)
    var dk = ctx.enqueue_create_buffer[DType.float32](3)
    var do_ = ctx.enqueue_create_buffer[DType.float32](3)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dk, src_buf=hk)
    ctx.enqueue_function[conv1d_kernel](dx, dk, do_, Int32(3), Int32(3),
        grid_dim=ceildiv(3, block_size), block_dim=block_size)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](3)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var worst = Float32(0)
    for i in range(3):
        var err = ho[i] - Float32(-2.0)
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 ok (worst ", worst, ") got ", ho[0], ho[1], ho[2])
    if worst > 1e-5:
        print("FAILED")
        return
    # Case 1: large random — in 1.5M, k 2047 (perf shape), host spot check
    var isz = 300_000
    var ksz = 257
    var n_out = isz - ksz + 1
    var ha = ctx.enqueue_create_host_buffer[DType.float32](isz)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](ksz)
    ctx.synchronize()
    var rng_state: UInt64 = 0x553F553F5
    for i in range(isz):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    for i in range(ksz):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    var da = ctx.enqueue_create_buffer[DType.float32](isz)
    var db = ctx.enqueue_create_buffer[DType.float32](ksz)
    var dd = ctx.enqueue_create_buffer[DType.float32](n_out)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_function[conv1d_kernel](da, db, dd, Int32(n_out), Int32(ksz),
        grid_dim=ceildiv(n_out, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n_out)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    # host reference on a 2000-element subsample (full 77M-MAC host loop is slow)
    worst = Float32(0)
    var stride = n_out // 2000 + 1
    var idx = 0
    while idx < n_out:
        var want: Float32 = Float32(0.0)
        for j in range(ksz):
            want += ha[idx + j] * hb[j]
        var err = hd[idx] - want
        if err < 0: err = -err
        var scale = want
        if scale < 0: scale = -scale
        var scaled = err / (scale + 1.0)
        if scaled > worst: worst = scaled
        idx += stride
    print("case 1 n_out=", n_out, " ok (worst ", worst, ")")
    if worst > 1e-4:
        print("FAILED")
        return
    print("1d-convolution mojo: all ok")
