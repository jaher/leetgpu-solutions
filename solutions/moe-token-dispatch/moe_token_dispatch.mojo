# MoE token dispatch (LeetGPU #91, medium) — Modular Mojo GPU kernel
# on the GB10. E-pass stable compaction (the CUDA design, atomic-
# free): per expert e, ONE program (single thread) walks all T tokens
# in index order with a running counter — rank = count of matching
# tokens before t; on match it copies the D-wide row to
# dispatched_x[e, rank]. Count for expert e is the final counter.
# T=16384 x E=8 serial walks are ~130k steps total — trivial. The
# single-thread walk IS the stable order (the sorting #15 contiguous-
# owner lesson taken to its simplest form).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def dispatch_kernel(x: Pointer[Float32, MutAnyOrigin],
                    ei: Pointer[Int32, MutAnyOrigin],
                    dx: Pointer[Float32, MutAnyOrigin],
                    tc: Pointer[Int32, MutAnyOrigin],
                    T: Int32, D: Int32, cap: Int32):
    # one thread (block 0); grid covers E experts via block_idx.x = e
    var e = Int(block_idx.x)
    var rank: Int32 = 0
    var t: Int = 0
    while t < Int(T):
        if Int(ei.unsafe_offset(t)[]) == e:
            var d: Int = 0
            while d < Int(D):
                dx.unsafe_offset((e * Int(cap) + Int(rank)) * Int(D) + d)[] = \
                    x.unsafe_offset(t * Int(D) + d)[]
                d += 1
            rank += 1
        t += 1
    tc.unsafe_offset(e)[] = rank


def run_case[T: Int, D: Int, E: Int, CAP: Int](ctx: DeviceContext,
        seed: UInt64) raises -> Bool:
    comptime t = T
    comptime d = D
    comptime e = E
    comptime cap = CAP
    var hx = ctx.enqueue_create_host_buffer[DType.float32](t * d)
    var hei = ctx.enqueue_create_host_buffer[DType.int32](t)
    var hdx = ctx.enqueue_create_host_buffer[DType.float32](e * cap * d)
    var htc = ctx.enqueue_create_host_buffer[DType.int32](e)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(t * d):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    for i in range(t):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hei[i] = Int32((rng_state >> 33) % UInt64(e))
    # host reference
    var href_dx = ctx.enqueue_create_host_buffer[DType.float32](e * cap * d)
    var href_tc = ctx.enqueue_create_host_buffer[DType.int32](e)
    ctx.synchronize()
    for i in range(e * cap * d):
        href_dx[i] = 0.0
    for k in range(e):
        var slot: Int = 0
        for i in range(t):
            if Int(hei[i]) == k:
                for j in range(d):
                    href_dx[(k * cap + slot) * d + j] = hx[i * d + j]
                slot += 1
        href_tc[k] = Int32(slot)
    # zero-fill the dispatched buffer (positions beyond counts may be
    # anything per the statement, but the reference compares ALL cells
    # at 1e-5 — the CUDA spec compares the full buffer against the
    # zero-filled reference)
    var hzero = ctx.enqueue_create_host_buffer[DType.float32](e * cap * d)
    ctx.synchronize()
    for i in range(e * cap * d):
        hzero[i] = 0.0
    var dxb = ctx.enqueue_create_buffer[DType.float32](e * cap * d)
    var dtc = ctx.enqueue_create_buffer[DType.int32](e)
    var dxi = ctx.enqueue_create_buffer[DType.float32](t * d)
    var dei = ctx.enqueue_create_buffer[DType.int32](t)
    ctx.enqueue_copy(dst_buf=dxi, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dei, src_buf=hei)
    ctx.enqueue_copy(dst_buf=dxb, src_buf=hzero)
    ctx.synchronize()
    ctx.enqueue_function[dispatch_kernel](dxi, dei, dxb, dtc, Int32(t),
        Int32(d), Int32(cap), grid_dim=e, block_dim=1)
    ctx.enqueue_copy(dst_buf=hdx, src_buf=dxb)
    ctx.enqueue_copy(dst_buf=htc, src_buf=dtc)
    ctx.synchronize()
    var bad = 0
    for i in range(e * cap * d):
        var diff = Float64(hdx[i]) - Float64(href_dx[i])
        if diff < 0:
            diff = -diff
        if diff > 1e-5 + 1e-5 * 2.0:
            bad += 1
            if bad <= 3:
                print("  dx[", i, "] got ", hdx[i], " want ", href_dx[i])
    for k in range(e):
        if Int(htc[k]) != Int(href_tc[k]):
            bad += 1
            if bad <= 3:
                print("  tc[", k, "] got ", htc[k], " want ", href_tc[k])
    print("case T=", t, " D=", d, " E=", e, " cap=", cap, " ok (bad ",
        bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 2, 2, 4](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[8, 4, 3, 8](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[100, 8, 4, 100](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[2048, 32, 8, 2048](ctx, 0x4444444):
        print("FAILED")
        return
    print("moe-token-dispatch mojo: all ok")
