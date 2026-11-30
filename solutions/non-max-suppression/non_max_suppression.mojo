# Non-Maximum Suppression (LeetGPU #117, hard) — Modular Mojo GPU
# kernels on the GB10. Greedy NMS:
#   order_kernel: thread per box i — rank[i] = #{j : score_j > score_i
#     OR (== AND j < i)} (stable score-desc order).
#   walk_kernel: ONE thread runs the sequential survivor walk over
#     ranks r = 0..N-1 — locate owner j (scan rank[j] == r), if
#     unsuppressed: keep[j] = 1, then suppress later-ranked
#     unsuppressed boxes with IoU strictly > thr (per-box fp64 IoU).
#     O(N^2) single-thread — fine for the self-check shapes.
# keep stays 0 for suppressed/untouched boxes (zero-initialized).
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def order_kernel(sc: Pointer[Float32, MutAnyOrigin],
                 rank: Pointer[Int32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var si = sc.unsafe_offset(i)[]
        var cnt: Int32 = 0
        var j: Int = 0
        while j < Int(N):
            var sj = sc.unsafe_offset(j)[]
            if sj > si or (sj == si and j < i):
                cnt += 1
            j += 1
        rank.unsafe_offset(i)[] = cnt


def walk_kernel(bx: Pointer[Float32, MutAnyOrigin],
                rank: Pointer[Int32, MutAnyOrigin],
                keep: Pointer[Int32, MutAnyOrigin],
                sup: Pointer[Int32, MutAnyOrigin],
                N: Int32, thr: Float32):
    var dummy = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if dummy == 0:
        var n = Int(N)
        var i: Int = 0
        # precompute areas in fp64 (recompute inline below instead —
        # no scratch; each IoU pair recomputes its areas)
        var r: Int = 0
        while r < n:
            # locate owner j with rank[j] == r
            var j: Int = 0
            var owner: Int = -1
            while j < n:
                if rank.unsafe_offset(j)[] == Int32(r):
                    owner = j
                    # break
                    j = n
                else:
                    j += 1
            if owner >= 0 and sup.unsafe_offset(owner)[] == 0:
                keep.unsafe_offset(owner)[] = 1
                var ax1 = Float64(bx.unsafe_offset(owner * 4 + 0)[])
                var ay1 = Float64(bx.unsafe_offset(owner * 4 + 1)[])
                var ax2 = Float64(bx.unsafe_offset(owner * 4 + 2)[])
                var ay2 = Float64(bx.unsafe_offset(owner * 4 + 3)[])
                var aarea = (ax2 - ax1) * (ay2 - ay1)
                var k: Int = 0
                while k < n:
                    if rank.unsafe_offset(k)[] > Int32(r) and \
                            sup.unsafe_offset(k)[] == 0:
                        var kx1 = Float64(bx.unsafe_offset(k * 4 + 0)[])
                        var ky1 = Float64(bx.unsafe_offset(k * 4 + 1)[])
                        var kx2 = Float64(bx.unsafe_offset(k * 4 + 2)[])
                        var ky2 = Float64(bx.unsafe_offset(k * 4 + 3)[])
                        var karea = (kx2 - kx1) * (ky2 - ky1)
                        var w = min(ax2, kx2) - max(ax1, kx1)
                        var h2 = min(ay2, ky2) - max(ay1, ky1)
                        if w < 0.0:
                            w = 0.0
                        if h2 < 0.0:
                            h2 = 0.0
                        var inter = w * h2
                        var union = aarea + karea - inter
                        var iou = inter / union
                        if iou > Float64(thr):
                            sup.unsafe_offset(k)[] = 1
                    k += 1
            r += 1


def run_case[N: Int](ctx: DeviceContext, kind: Int) raises -> Bool:
    # kind 0: statement example; 1: random clusters; 2: equal scores;
    # 3: identical boxes; 4: disjoint; 5: zero threshold
    comptime n = N
    var hbx = ctx.enqueue_create_host_buffer[DType.float32](n * 4)
    var hsc = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hkeep = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    var rng_state: UInt64 = 0x117117117
    if kind == 0:
        var vals = [0.0, 0.0, 40.0, 40.0, 5.0, 5.0, 45.0, 45.0,
                    60.0, 0.0, 100.0, 40.0, 65.0, 5.0, 105.0, 45.0,
                    30.0, 50.0, 70.0, 90.0, 35.0, 55.0, 75.0, 95.0]
        for i in range(24):
            hbx[i] = Float32(vals[i])
        hsc[0] = 0.90
        hsc[1] = 0.75
        hsc[2] = 0.95
        hsc[3] = 0.60
        hsc[4] = 0.55
        hsc[5] = 0.50
    elif kind == 1:
        for i in range(n):
            var cx = Float64((rng_state >> 33) % 800) - 400
            var cy = Float64((rng_state >> 35) % 800) - 400
            var sw = Float64((rng_state >> 37) % 30) + 10
            var sh = Float64((rng_state >> 41) % 30) + 10
            hbx[i * 4 + 0] = Float32(cx - sw / 2)
            hbx[i * 4 + 1] = Float32(cy - sh / 2)
            hbx[i * 4 + 2] = Float32(cx + sw / 2)
            hbx[i * 4 + 3] = Float32(cy + sh / 2)
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hsc[i] = Float32((rng_state >> 33) % 1000) / 1000.0
    elif kind == 2:
        hbx[0] = 0.0
        hbx[1] = 0.0
        hbx[2] = 10.0
        hbx[3] = 10.0
        hbx[4] = 1.0
        hbx[5] = 1.0
        hbx[6] = 11.0
        hbx[7] = 11.0
        hbx[8] = 20.0
        hbx[9] = 20.0
        hbx[10] = 30.0
        hbx[11] = 30.0
        hbx[12] = 2.0
        hbx[13] = 2.0
        hbx[14] = 12.0
        hbx[15] = 12.0
        for i in range(n):
            hsc[i] = 0.7
    elif kind == 3:
        for i in range(n):
            hbx[i * 4 + 0] = 10.0
            hbx[i * 4 + 1] = 10.0
            hbx[i * 4 + 2] = 30.0
            hbx[i * 4 + 3] = 30.0
            hsc[i] = Float32((rng_state >> 33) % 1000) / 1000.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
    elif kind == 4:
        for i in range(n):
            hbx[i * 4 + 0] = Float32(i * 100)
            hbx[i * 4 + 1] = 0.0
            hbx[i * 4 + 2] = Float32(i * 100 + 50)
            hbx[i * 4 + 3] = 50.0
            hsc[i] = Float32((rng_state >> 33) % 1000) / 1000.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
    else:
        hbx[0] = 0.0
        hbx[1] = 0.0
        hbx[2] = 10.0
        hbx[3] = 10.0
        hbx[4] = 5.0
        hbx[5] = 5.0
        hbx[6] = 15.0
        hbx[7] = 15.0
        hbx[8] = 20.0
        hbx[9] = 20.0
        hbx[10] = 30.0
        hbx[11] = 30.0
        hsc[0] = 0.9
        hsc[1] = 0.8
        hsc[2] = 0.7
    for i in range(n):
        hkeep[i] = 0
    # fp64 host reference (same sequential walk)
    var rrank = ctx.enqueue_create_host_buffer[DType.int32](n)
    var rsup = ctx.enqueue_create_host_buffer[DType.int32](n)
    var rkeep = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    for i in range(n):
        rsup[i] = 0
        rkeep[i] = 0
        var si = Float64(hsc[i])
        var cnt: Int32 = 0
        for j in range(n):
            var sj = Float64(hsc[j])
            if sj > si or (sj == si and j < i):
                cnt += 1
        rrank[i] = cnt
    var thr = 0.5
    if kind == 5:
        thr = 0.0
    var r: Int = 0
    while r < n:
        var owner: Int = -1
        for j in range(n):
            if rrank[j] == Int32(r):
                owner = j
                break
        if owner >= 0 and rsup[owner] == 0:
            rkeep[owner] = 1
            var ax1 = Float64(hbx[owner * 4 + 0])
            var ay1 = Float64(hbx[owner * 4 + 1])
            var ax2 = Float64(hbx[owner * 4 + 2])
            var ay2 = Float64(hbx[owner * 4 + 3])
            var aarea = (ax2 - ax1) * (ay2 - ay1)
            for k in range(n):
                if rrank[k] > Int32(r) and rsup[k] == 0:
                    var kx1 = Float64(hbx[k * 4 + 0])
                    var ky1 = Float64(hbx[k * 4 + 1])
                    var kx2 = Float64(hbx[k * 4 + 2])
                    var ky2 = Float64(hbx[k * 4 + 3])
                    var karea = (kx2 - kx1) * (ky2 - ky1)
                    var w = min(ax2, kx2) - max(ax1, kx1)
                    var h2 = min(ay2, ky2) - max(ay1, ky1)
                    if w < 0.0:
                        w = 0.0
                    if h2 < 0.0:
                        h2 = 0.0
                    var inter = w * h2
                    var union = aarea + karea - inter
                    if inter / union > thr:
                        rsup[k] = 1
        r += 1
    # device path
    var dbx = ctx.enqueue_create_buffer[DType.float32](n * 4)
    var dsc = ctx.enqueue_create_buffer[DType.float32](n)
    var dkeep = ctx.enqueue_create_buffer[DType.int32](n)
    var dsup = ctx.enqueue_create_buffer[DType.int32](n)
    var drank = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=dbx, src_buf=hbx)
    ctx.enqueue_copy(dst_buf=dsc, src_buf=hsc)
    var hzero = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    for i in range(n):
        hzero[i] = 0
    ctx.enqueue_copy(dst_buf=dsup, src_buf=hzero)
    ctx.enqueue_copy(dst_buf=dkeep, src_buf=hkeep)
    ctx.synchronize()
    ctx.enqueue_function[order_kernel](dsc, drank, Int32(n),
        grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_function[walk_kernel](dbx, drank, dkeep, dsup, Int32(n),
        Float32(thr), grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_buf=hkeep, src_buf=dkeep)
    ctx.synchronize()

    var bad = 0
    for i in range(n):
        if hkeep[i] != rkeep[i]:
            bad += 1
            if bad <= 3:
                print("  keep[", i, "] got ", hkeep[i], " want ", rkeep[i])
    print("case N=", n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[6](ctx, 0):
        print("FAILED")
        return
    if not run_case[1](ctx, 1):
        print("FAILED")
        return
    if not run_case[4](ctx, 2):
        print("FAILED")
        return
    if not run_case[6](ctx, 3):
        print("FAILED")
        return
    if not run_case[8](ctx, 4):
        print("FAILED")
        return
    if not run_case[3](ctx, 5):
        print("FAILED")
        return
    if not run_case[64](ctx, 1):
        print("FAILED")
        return
    print("non-max-suppression mojo: all ok")
