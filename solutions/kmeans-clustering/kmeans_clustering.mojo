# K-means clustering (LeetGPU #20, hard) — Modular Mojo GPU kernels
# on the GB10. Lloyd's algorithm, two kernels per iteration (the CUDA
# design, atomic-free on this driver path):
#   assign: one THREAD per point scans all k centroids (fp32 squared
#     distances, strict < keeps the FIRST minimum on ties = lowest
#     index); the changed-flag comes from a device Int written with
#     a plain conditional store — duplicate writes of the SAME value
#     1 are benign (the fused-logit #121 `seen` pattern), no atomics.
#   update: one THREAD per centroid streams all n points, fp64
#     summing x/y of assigned points; divides if count > 0, else
#     keeps the previous centroid. Host loop stops when changed == 0
#     (read back after sync); the update runs every iteration incl.
#     the no-change one (final centroids = means of final labels).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def assign_kernel(dx: Pointer[Float32, MutAnyOrigin],
                  dy: Pointer[Float32, MutAnyOrigin],
                  cx: Pointer[Float32, MutAnyOrigin],
                  cy: Pointer[Float32, MutAnyOrigin],
                  lab: Pointer[Int32, MutAnyOrigin],
                  changed: Pointer[Int32, MutAnyOrigin],
                  N: Int32, K: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var x = dx.unsafe_offset(i)[]
        var y = dy.unsafe_offset(i)[]
        var best: Int = 0
        var c0x = x - cx.unsafe_offset(0)[]
        var c0y = y - cy.unsafe_offset(0)[]
        var bd = c0x * c0x + c0y * c0y
        var c: Int = 1
        while c < Int(K):
            var ddx = x - cx.unsafe_offset(c)[]
            var ddy = y - cy.unsafe_offset(c)[]
            var d = ddx * ddx + ddy * ddy
            if d < bd:
                bd = d
                best = c
            c += 1
        var old = Int(lab.unsafe_offset(i)[])
        lab.unsafe_offset(i)[] = Int32(best)
        if old != best:
            changed.unsafe_offset(0)[] = 1


def update_kernel(dx: Pointer[Float32, MutAnyOrigin],
                  dy: Pointer[Float32, MutAnyOrigin],
                  lab: Pointer[Int32, MutAnyOrigin],
                  cx: Pointer[Float32, MutAnyOrigin],
                  cy: Pointer[Float32, MutAnyOrigin],
                  N: Int32, K: Int32):
    var c = Int(block_idx.x)
    if c < Int(K):
        var sx: Float32 = 0.0
        var sy: Float32 = 0.0
        var cnt: Float32 = 0.0
        var i: Int = 0
        while i < Int(N):
            if lab.unsafe_offset(i)[] == Int32(c):
                sx += Float32(dx.unsafe_offset(i)[])
                sy += Float32(dy.unsafe_offset(i)[])
                cnt += 1.0
            i += 1
        if cnt > 0.0:
            cx.unsafe_offset(c)[] = Float32(sx / cnt)
            cy.unsafe_offset(c)[] = Float32(sy / cnt)
        # cnt == 0: empty cluster keeps its previous centroid


def run_case[N: Int](ctx: DeviceContext, seed: UInt64, K: Int,
        MIT: Int, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: two clusters; 2: k random blobs
    comptime n = N
    var k = K
    var mit = MIT
    var hdx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hdy = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hcx = ctx.enqueue_create_host_buffer[DType.float32](k)
    var hcy = ctx.enqueue_create_host_buffer[DType.float32](k)
    var hlab = ctx.enqueue_create_host_buffer[DType.int32](n)
    var hfcx = ctx.enqueue_create_host_buffer[DType.float32](k)
    var hfcy = ctx.enqueue_create_host_buffer[DType.float32](k)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        var ex = [1.0, 2.0, 8.0, 9.0]
        # comptime lists don't iterate — hardcode
        hdx[0] = 1.0
        hdx[1] = 2.0
        hdx[2] = 8.0
        hdx[3] = 9.0
        hdy[0] = 1.0
        hdy[1] = 2.0
        hdy[2] = 8.0
        hdy[3] = 9.0
        hcx[0] = 1.0
        hcx[1] = 8.0
        hcy[0] = 1.0
        hcy[1] = 8.0
    else:
        for i in range(n):
            var cl = Float32(i % k) * 10.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hdx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0 + cl
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hdy[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0 + cl
        for c in range(k):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hcx[c] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hcy[c] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference (Lloyd's, same semantics)
    var rcx = ctx.enqueue_create_host_buffer[DType.float64](k)
    var rcy = ctx.enqueue_create_host_buffer[DType.float64](k)
    var rlab = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    for c in range(k):
        rcx[c] = Float64(hcx[c])
        rcy[c] = Float64(hcy[c])
    for i in range(n):
        rlab[i] = 0
    for it in range(mit):
        var changed = False
        for i in range(n):
            var best: Int = 0
            var ddx = Float64(hdx[i]) - rcx[0]
            var ddy = Float64(hdy[i]) - rcy[0]
            var bd = ddx * ddx + ddy * ddy
            for c in range(1, k):
                var ddx2 = Float64(hdx[i]) - rcx[c]
                var ddy2 = Float64(hdy[i]) - rcy[c]
                var d = ddx2 * ddx2 + ddy2 * ddy2
                if d < bd:
                    bd = d
                    best = c
            if rlab[i] != Int32(best):
                rlab[i] = Int32(best)
                changed = True
        var sx = ctx.enqueue_create_host_buffer[DType.float64](k)
        var sy = ctx.enqueue_create_host_buffer[DType.float64](k)
        var cnt = ctx.enqueue_create_host_buffer[DType.int32](k)
        ctx.synchronize()
        for c in range(k):
            sx[c] = 0.0
            sy[c] = 0.0
            cnt[c] = 0
        for i in range(n):
            var li = Int(rlab[i])
            sx[li] += Float64(hdx[i])
            sy[li] += Float64(hdy[i])
            cnt[li] += 1
        for c in range(k):
            if cnt[c] > 0:
                rcx[c] = sx[c] / Float64(cnt[c])
                rcy[c] = sy[c] / Float64(cnt[c])
        if not changed:
            break
    # device path
    var ddx = ctx.enqueue_create_buffer[DType.float32](n)
    var ddy = ctx.enqueue_create_buffer[DType.float32](n)
    var dcx = ctx.enqueue_create_buffer[DType.float32](k)
    var dcy = ctx.enqueue_create_buffer[DType.float32](k)
    var dlab = ctx.enqueue_create_buffer[DType.int32](n)
    var dchg = ctx.enqueue_create_buffer[DType.int32](1)
    var hzero = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.synchronize()
    hzero[0] = 0
    ctx.enqueue_copy(dst_buf=ddx, src_buf=hdx)
    ctx.enqueue_copy(dst_buf=ddy, src_buf=hdy)
    ctx.enqueue_copy(dst_buf=dcx, src_buf=hcx)
    ctx.enqueue_copy(dst_buf=dcy, src_buf=hcy)
    ctx.enqueue_copy(dst_buf=dlab, src_buf=hlab)
    ctx.synchronize()
    for it in range(mit):
        ctx.enqueue_copy(dst_buf=dchg, src_buf=hzero)
        ctx.enqueue_function[assign_kernel](ddx, ddy, dcx, dcy, dlab,
            dchg, Int32(n), Int32(k), grid_dim=(n + 255) // 256,
            block_dim=256)
        ctx.enqueue_function[update_kernel](ddx, ddy, dlab, dcx, dcy,
            Int32(n), Int32(k), grid_dim=k, block_dim=1)
        ctx.enqueue_copy(dst_buf=hzero, src_buf=dchg)
        ctx.synchronize()
        if hzero[0] == 0:
            break
    var holab = ctx.enqueue_create_host_buffer[DType.int32](n)
    var hocx = ctx.enqueue_create_host_buffer[DType.float32](k)
    var hocv = ctx.enqueue_create_host_buffer[DType.float32](k)
    ctx.synchronize()
    ctx.enqueue_copy(dst_buf=holab, src_buf=dlab)
    ctx.enqueue_copy(dst_buf=hocx, src_buf=dcx)
    ctx.enqueue_copy(dst_buf=hocv, src_buf=dcy)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        if holab[i] != rlab[i]:
            bad += 1
            if bad <= 3:
                print("  lab[", i, "] got ", holab[i], " want ", rlab[i])
    for c in range(k):
        var gx = Float64(hocx[c])
        var gy = Float64(hocv[c])
        var wx = rcx[c]
        var wy = rcy[c]
        var dfx = gx - wx
        if dfx < 0:
            dfx = -dfx
        var dfy = gy - wy
        if dfy < 0:
            dfy = -dfy
        var awx = wx if wx > 0 else -wx
        var awy = wy if wy > 0 else -wy
        if dfx > 0.01 + 0.01 * awx or dfy > 0.01 + 0.01 * awy:
            bad += 1
            if bad <= 3:
                print("  cent[", c, "] got (", gx, ",", gy, ") want (",
                    wx, ",", wy, ")")
    print("case N=", n, " k=", k, " mit=", mit, " kind=", kind,
        " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4](ctx, 0, 2, 10, 0):
        print("FAILED")
        return
    if not run_case[64](ctx, 0x1111111, 2, 10, 1):
        print("FAILED")
        return
    if not run_case[256](ctx, 0x2222222, 3, 10, 2):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0x3333333, 5, 30, 2):
        print("FAILED")
        return
    print("kmeans-clustering mojo: all ok")
