# RMS normalization (LeetGPU #50) — Modular Mojo GPU kernels on the GB10.
# Global 1-D RMSNorm: rms = sqrt(mean(x^2) + eps); out = gamma*x/rms+beta.
# Mojo 1.2.0, max.gpu API. Two-kernel partials scheme (reduction round):
# per-block sum-of-squares into per-lane slots, host folds, then the
# normalize pass with the scalar rms.
from std.math import ceildiv, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 256


def sqsum_kernel(x: Pointer[Float32, MutAnyOrigin],
                 part: Pointer[Float32, MutAnyOrigin], n: Int32):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = bid * block_size
    var end = start + block_size
    if end > Int(n):
        end = Int(n)
    var acc: Float32 = Float32(0.0)
    var i = start + lane
    while i < end:
        var v = x.unsafe_offset(i)[]
        acc += v * v
        i += block_size
    part.unsafe_offset(bid * block_size + lane)[] = acc


def norm_kernel(x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                inv_rms_gamma: Float32, beta: Float32, n: Int32):
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid < Int(n):
        dst.unsafe_offset(tid)[] = x.unsafe_offset(tid)[] * inv_rms_gamma + beta


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example [1,2,3,4], gamma=1, beta=0, eps=1e-5
    # mean sq = 7.5; rms = sqrt(7.50001) = 2.738613
    comptime n0 = 4
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.synchronize()
    hx[0] = Float32(1.0)
    hx[1] = Float32(2.0)
    hx[2] = Float32(3.0)
    hx[3] = Float32(4.0)
    var nb0 = ceildiv(n0, block_size)
    var dx = ctx.enqueue_create_buffer[DType.float32](n0)
    var dp = ctx.enqueue_create_buffer[DType.float32](nb0 * block_size)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_function[sqsum_kernel](dx, dp, Int32(n0),
        grid_dim=nb0, block_dim=block_size)
    var hp = ctx.enqueue_create_host_buffer[DType.float32](nb0 * block_size)
    ctx.enqueue_copy(dst_buf=hp, src_buf=dp)
    ctx.synchronize()
    var sq: Float64 = 0.0
    for i in range(nb0 * block_size):
        sq += Float64(hp[i])
    var mean_sq = sq / Float64(n0)
    var rms = sqrt(mean_sq + 1e-5)
    var dd = ctx.enqueue_create_buffer[DType.float32](n0)
    ctx.enqueue_function[norm_kernel](dx, dd, Float32(1.0 / rms), Float32(0.0), Int32(n0),
        grid_dim=ceildiv(n0, block_size), block_dim=block_size)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n0)
    ctx.enqueue_copy(dst_buf=hd, src_buf=dd)
    ctx.synchronize()
    # host reference
    var hsq: Float64 = 0.0
    for i in range(n0):
        hsq += Float64(hx[i]) * Float64(hx[i])
    var hrms = sqrt(hsq / Float64(n0) + 1e-5)
    var worst = Float32(0)
    for i in range(n0):
        var want = Float32(Float64(hx[i]) / hrms)
        var err = hd[i] - want
        if err < 0: err = -err
        if err > worst: worst = err
    print("case 0 ok (worst ", worst, ") got ", hd[0], hd[1], hd[2], hd[3])
    if worst > 1e-5:
        print("FAILED")
        return
    # Case 1: large random (odd), [-10, 10], gamma=1.5
    var n = 100_003
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x154015401
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var nb = ceildiv(n, block_size)
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    var dpa = ctx.enqueue_create_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_function[sqsum_kernel](da, dpa, Int32(n),
        grid_dim=nb, block_dim=block_size)
    var hpa = ctx.enqueue_create_host_buffer[DType.float32](nb * block_size)
    ctx.enqueue_copy(dst_buf=hpa, src_buf=dpa)
    ctx.synchronize()
    sq = 0.0
    for i in range(nb * block_size):
        sq += Float64(hpa[i])
    rms = sqrt(sq / Float64(n) + 1e-5)
    var dda = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[norm_kernel](da, dda, Float32(1.5 / rms), Float32(0.0), Int32(n),
        grid_dim=ceildiv(n, block_size), block_dim=block_size)
    var hda = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=hda, src_buf=dda)
    ctx.synchronize()
    var hsq2: Float64 = 0.0
    for i in range(n):
        hsq2 += Float64(ha[i]) * Float64(ha[i])
    var hrms2 = sqrt(hsq2 / Float64(n) + 1e-5)
    worst = Float32(0)
    var idx = 0
    var stride = n // 2000 + 1
    while idx < n:
        var want = Float32(1.5 * Float64(ha[idx]) / hrms2)
        var err = hda[idx] - want
        if err < 0: err = -err
        if err > worst: worst = err
        idx += stride
    print("case 1 n=", n, " ok (worst ", worst, ")")
    if worst > 1e-5:
        print("FAILED")
        return
    print("rms-normalization mojo: all ok")
