# Categorical cross-entropy loss (LeetGPU #25) — Modular Mojo GPU kernels
# on the GB10. loss[0] = mean over rows of (log_sum_exp(row) - logit[row,
# true]). Mojo 1.2.0, max.gpu API.
# Row kernel: one block per row; 256 lanes stride over the row's C
# logits — pass 1 computes the per-lane max into slots (host folds for
# the row max), pass 2 accumulates exp(x - m) per lane (host folds for
# the row sum); lane 0 then writes lse - true_logit. Host reduces the N
# per-row losses (fp64) and divides by N.
from std.math import ceildiv, exp, log
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime lanes = 256


def row_max_kernel(lg: Pointer[Float32, MutAnyOrigin],
                   part: Pointer[Float32, MutAnyOrigin],
                   c: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var m = Float32(-1e30)
    var i = lane
    while i < Int(c):
        var v = lg.unsafe_offset(row * Int(c) + i)[]
        if v > m:
            m = v
        i += lanes
    part.unsafe_offset(row * lanes + lane)[] = m


def row_expsum_kernel(lg: Pointer[Float32, MutAnyOrigin],
                      m: Float32,
                      part: Pointer[Float32, MutAnyOrigin],
                      c: Int32):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc: Float32 = Float32(0.0)
    var i = lane
    while i < Int(c):
        acc += exp(lg.unsafe_offset(row * Int(c) + i)[] - m)
        i += lanes
    part.unsafe_offset(row * lanes + lane)[] = acc


def main() raises:
    var ctx = DeviceContext()
    # Case 0: statement example logits [[1,2,3],[3,2,1]], labels [2,0]
    # row0: m=3, lse=3+log(e^-2+e^-1+1)=3+log(1.5032)=3.407605; loss0=lse-3=0.407605
    # row1: m=3, lse=3+log(1+e^-1+e^-2)=3.407605; loss1=lse-3=0.407605
    # mean = 0.407605
    comptime n0 = 2
    comptime c0 = 3
    var hlg = ctx.enqueue_create_host_buffer[DType.float32](n0 * c0)
    ctx.synchronize()
    hlg[0] = Float32(1.0)
    hlg[1] = Float32(2.0)
    hlg[2] = Float32(3.0)
    hlg[3] = Float32(3.0)
    hlg[4] = Float32(2.0)
    hlg[5] = Float32(1.0)
    comptime labels = (2, 0)
    var dlg = ctx.enqueue_create_buffer[DType.float32](n0 * c0)
    ctx.enqueue_copy(dst_buf=dlg, src_buf=hlg)
    var dpart = ctx.enqueue_create_buffer[DType.float32](n0 * lanes)
    ctx.enqueue_function[row_max_kernel](dlg, dpart, Int32(c0),
        grid_dim=n0, block_dim=lanes)
    var hpart = ctx.enqueue_create_host_buffer[DType.float32](n0 * lanes)
    ctx.enqueue_copy(dst_buf=hpart, src_buf=dpart)
    ctx.synchronize()
    var dpart2 = ctx.enqueue_create_buffer[DType.float32](n0 * lanes)
    var losses: Float64 = 0.0
    comptime for row in range(n0):
        comptime lab = labels[row]
        var m = hpart[row * lanes + 0]
        for l in range(1, lanes):
            if hpart[row * lanes + l] > m:
                m = hpart[row * lanes + l]
        ctx.enqueue_function[row_expsum_kernel](dlg, Float32(m), dpart2, Int32(c0),
            grid_dim=n0, block_dim=lanes)
        var hpart2 = ctx.enqueue_create_host_buffer[DType.float32](n0 * lanes)
        ctx.enqueue_copy(dst_buf=hpart2, src_buf=dpart2)
        ctx.synchronize()
        var s: Float64 = 0.0
        for l in range(lanes):
            s += Float64(hpart2[row * lanes + l])
        var lse = Float64(m) + log(s)
        var true_logit = Float64(hlg[row * c0 + lab])
        losses += lse - true_logit
    var mean0 = losses / Float64(n0)
    var want0: Float64 = 0.407605
    var err = abs(Float32(mean0) - Float32(want0))
    print("case 0 mean loss ", mean0, " (want ~0.4076) err ", err)
    if err > 1e-4:
        print("FAILED")
        return
    print("case 0 ok")
    # Case 1: large random (odd N), C=64, [-10, 10]
    var n = 1003
    var c = 64
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n * c)
    ctx.synchronize()
    var rng_state: UInt64 = 0xB540B540B
    for i in range(n * c):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var hlab = ctx.enqueue_create_host_buffer[DType.uint32](n)
    ctx.synchronize()
    for i in range(n):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hlab[i] = UInt32((rng_state >> 33) % UInt64(c))
    var da = ctx.enqueue_create_buffer[DType.float32](n * c)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    var dp1 = ctx.enqueue_create_buffer[DType.float32](n * lanes)
    ctx.enqueue_function[row_max_kernel](da, dp1, Int32(c),
        grid_dim=n, block_dim=lanes)
    var hp1 = ctx.enqueue_create_host_buffer[DType.float32](n * lanes)
    ctx.enqueue_copy(dst_buf=hp1, src_buf=dp1)
    ctx.synchronize()
    var dp2 = ctx.enqueue_create_buffer[DType.float32](n * lanes)
    var loss_total: Float64 = 0.0
    for row in range(n):
        var m = hp1[row * lanes + 0]
        for l in range(1, lanes):
            if hp1[row * lanes + l] > m:
                m = hp1[row * lanes + l]
        ctx.enqueue_function[row_expsum_kernel](da, Float32(m), dp2, Int32(c),
            grid_dim=n, block_dim=lanes)
        var hp2 = ctx.enqueue_create_host_buffer[DType.float32](n * lanes)
        ctx.enqueue_copy(dst_buf=hp2, src_buf=dp2)
        ctx.synchronize()
        var s: Float64 = 0.0
        for l in range(lanes):
            s += Float64(hp2[row * lanes + l])
        var lse = Float64(m) + log(s)
        var true_logit = Float64(ha[row * c + Int(hlab[row])])
        loss_total += lse - true_logit
    var mean1 = loss_total / Float64(n)
    # host reference (full, fp64)
    var ref_total: Float64 = 0.0
    for row in range(n):
        var m = Float64(ha[row * c + 0])
        for j in range(1, c):
            var v = Float64(ha[row * c + j])
            if v > m:
                m = v
        var s: Float64 = 0.0
        for j in range(c):
            s += exp(Float64(ha[row * c + j]) - m)
        var lse = m + log(s)
        ref_total += lse - Float64(ha[row * c + Int(hlab[row])])
    var ref_mean = ref_total / Float64(n)
    var rel = abs(Float32(mean1) - Float32(ref_mean)) / Float32(abs(ref_mean))
    print("case 1 n=", n, " mean loss ", mean1, " ref ", ref_mean, " rel-err ", rel)
    if rel > 1e-5:
        print("FAILED")
        return
    print("categorical-cross-entropy-loss mojo: all ok")
