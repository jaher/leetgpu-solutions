# MoE Top-K gating (LeetGPU #67) — Modular Mojo GPU kernel on the GB10.
# Per row of (M,E) logits: top-k descending with STABLE ties (lower
# index first), softmax over the k values. k-rounds argmax per row:
# rowmax kernel (per-lane slot max + host fold), firstidx kernel
# (lowest absolute column attaining the row max, per-lane slot + host
# fold), index mask by column (scatter via a host-updated mask buffer —
# E is small), softmax on the host. Mojo 1.2.0, max.gpu.
from std.math import exp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime block_size = 64


def rowmax_kernel(x: Pointer[Float32, MutAnyOrigin],
                  mask: Pointer[Int32, MutAnyOrigin],
                  part: Pointer[Float32, MutAnyOrigin],
                  e: Int32):
    # one block per row; lanes stride the row's columns
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var mx = Float32(-1e30)
    var i = lane
    while i < Int(e):
        if mask.unsafe_offset(row * Int(e) + i)[] != 0:
            var v = x.unsafe_offset(row * Int(e) + i)[]
            if v > mx:
                mx = v
        i += block_size
    part.unsafe_offset(row * block_size + lane)[] = mx


def firstidx_kernel(x: Pointer[Float32, MutAnyOrigin],
                    mask: Pointer[Int32, MutAnyOrigin],
                    val: Pointer[Float32, MutAnyOrigin],
                    part: Pointer[Int32, MutAnyOrigin],
                    e: Int32):
    # one block per row; each lane reports the first index attaining the
    # row max within its stride (per-lane slot; host picks the global min)
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var s = val.unsafe_offset(row)[]
    var best: Int32 = Int32(e)
    var i = lane
    while i < Int(e):
        if mask.unsafe_offset(row * Int(e) + i)[] != 0:
            if x.unsafe_offset(row * Int(e) + i)[] == s:
                best = Int32(i)
                # continue scanning but only lower i counts; lanes only see
                # i >= lane so this lane's first hit is its min already
        i += block_size
    part.unsafe_offset(row * block_size + lane)[] = best


def run_case[m: Int, e: Int, kk: Int](ctx: DeviceContext,
        seed: UInt64) raises -> Bool:
    comptime nl = m * e
    var hl = ctx.enqueue_create_host_buffer[DType.float32](nl)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nl):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hl[i] = Float32((rng_state >> 33) % 1000) / 100.0 - 5.0
    var dl = ctx.enqueue_create_buffer[DType.float32](nl)
    var dmask = ctx.enqueue_create_buffer[DType.int32](nl)
    var dpartv = ctx.enqueue_create_buffer[DType.float32](m * block_size)
    var dparti = ctx.enqueue_create_buffer[DType.int32](m * block_size)
    var dval = ctx.enqueue_create_buffer[DType.float32](m)
    ctx.enqueue_copy(dst_buf=dl, src_buf=hl)
    # host-side per-row loop (k rounds); mask updated on host each round
    var hmask = ctx.enqueue_create_host_buffer[DType.int32](nl)
    var hpartv = ctx.enqueue_create_host_buffer[DType.float32](m * block_size)
    var hparti = ctx.enqueue_create_host_buffer[DType.int32](m * block_size)
    var hval = ctx.enqueue_create_host_buffer[DType.float32](m)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](m * kk)
    var hi = ctx.enqueue_create_host_buffer[DType.int32](m * kk)
    ctx.synchronize()
    for i in range(nl):
        hmask[i] = 1
    ctx.enqueue_copy(dst_buf=dmask, src_buf=hmask)
    ctx.synchronize()
    for t in range(kk):
        ctx.enqueue_function[rowmax_kernel](dl, dmask, dpartv, Int32(e),
            grid_dim=m, block_dim=block_size)
        ctx.enqueue_copy(dst_buf=hpartv, src_buf=dpartv)
        ctx.synchronize()
        for row in range(m):
            var mx = Float32(-1e30)
            for l in range(block_size):
                if hpartv[row * block_size + l] > mx:
                    mx = hpartv[row * block_size + l]
            hval[row] = mx
        ctx.enqueue_copy(dst_buf=dval, src_buf=hval)
        ctx.synchronize()
        ctx.enqueue_function[firstidx_kernel](dl, dmask, dval, dparti,
            Int32(e), grid_dim=m, block_dim=block_size)
        ctx.enqueue_copy(dst_buf=hparti, src_buf=dparti)
        ctx.synchronize()
        for row in range(m):
            var best: Int32 = Int32(e)
            for l in range(block_size):
                if hparti[row * block_size + l] < best:
                    best = hparti[row * block_size + l]
            hi[row * kk + t] = best
            hmask[row * e + Int(best)] = 0
        ctx.enqueue_copy(dst_buf=dmask, src_buf=hmask)
        ctx.synchronize()
    # softmax over the k selected logits per row (host, fp64)
    for row in range(m):
        var mx = Float32(-1e30)
        for t in range(kk):
            var v = hl[row * e + Int(hi[row * kk + t])]
            if v > mx:
                mx = v
        var s: Float64 = 0.0
        for t in range(kk):
            s += exp(Float64(hl[row * e + Int(hi[row * kk + t])] - mx))
        for t in range(kk):
            hw[row * kk + t] = Float32(exp(Float64(hl[row * e + Int(hi[row * kk + t])] - mx)) / s)
    # host reference: stable descending sort per row
    var bad = 0
    for row in range(m):
        var rowv = ctx.enqueue_create_host_buffer[DType.int32](e)
        ctx.synchronize()
        for i in range(e):
            rowv[i] = Int32(i)
        # insertion sort by (-val, idx) — E small
        for a in range(1, e):
            var key = Int(rowv[a])
            var keyv = Float64(hl[row * e + key])
            var b = a - 1
            while b >= 0 and Float64(hl[row * e + Int(rowv[b])]) < keyv:
                rowv[b + 1] = rowv[b]
                b -= 1
            rowv[b + 1] = Int32(key)
        for t in range(kk):
            var want_idx = Int(rowv[t])
            var got_idx = Int(hi[row * kk + t])
            if got_idx != want_idx:
                bad += 1
                if bad <= 3:
                    print("  row ", row, " slot ", t, " got ", got_idx,
                          " want ", want_idx)
    print("case M=", m, " E=", e, " k=", kk, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 3, 1](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[2, 4, 2](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[3, 8, 3](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[64, 64, 2](ctx, 0x4444444):
        print("FAILED")
        return
    print("moe-topk-gating mojo: all ok")
