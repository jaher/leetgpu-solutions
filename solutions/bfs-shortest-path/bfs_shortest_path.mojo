# BFS shortest path on an unweighted 2D grid (LeetGPU #46, hard) —
# Modular Mojo GPU kernels on the GB10. 4-direction moves, 0 = free,
# 1 = obstacle; return steps or -1. Level-synchronous FRONTIER-FREE
# BFS (atomic-free on this driver path): each stage relaxes the whole
# dist plane — thread per cell takes the min of its 4 neighbors'
# dists, +1, applied where smaller than the current value; a changed
# flag per cell (benign duplicate store of 1, no atomics) drives the
# host loop. A cell claimed at level L by any neighbor gets L+1 —
# the first claim is optimal by BFS, so no claim races to resolve.
# Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def relax_kernel(grid: Pointer[Int32, MutAnyOrigin],
                 dist: Pointer[Int32, MutAnyOrigin],
                 rows: Int32, cols: Int32,
                 changed: Pointer[Int32, MutAnyOrigin]):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(rows) * Int(cols)
    if i < n:
        var r = i // Int(cols)
        var c = i % Int(cols)
        var d = dist.unsafe_offset(i)[]
        var INF: Int32 = 2147483647
        var best = INF
        if r > 0:
            var v = dist.unsafe_offset(i - Int(cols))[]
            if v < best:
                best = v
        if r < Int(rows) - 1:
            var v = dist.unsafe_offset(i + Int(cols))[]
            if v < best:
                best = v
        if c > 0:
            var v = dist.unsafe_offset(i - 1)[]
            if v < best:
                best = v
        if c < Int(cols) - 1:
            var v = dist.unsafe_offset(i + 1)[]
            if v < best:
                best = v
        var free = grid.unsafe_offset(i)[] == 0
        var nd = d
        if free and best + 1 < d:
            nd = best + 1
        dist.unsafe_offset(i)[] = nd
        if nd != d:
            changed.unsafe_offset(i)[] = 1


def run_case[ROWS: Int, COLS: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int, sr: Int, sc: Int, er: Int, ec: Int) raises -> Bool:
    # kind 0: statement example grids (hand-built); 1: open corridor;
    # 2: ring-wall serpentine; 3: random density; 4: walled
    comptime n = ROWS * COLS
    var hgrid = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0 and ROWS == 4:
        var vals = ctx.enqueue_create_host_buffer[DType.int32](16)
        ctx.synchronize()
        vals[0] = 0
        vals[1] = 0
        vals[2] = 0
        vals[3] = 0
        vals[4] = 1
        vals[5] = 1
        vals[6] = 0
        vals[7] = 1
        vals[8] = 0
        vals[9] = 0
        vals[10] = 0
        vals[11] = 0
        vals[12] = 0
        vals[13] = 1
        vals[14] = 1
        vals[15] = 0
        for i in range(n):
            hgrid[i] = vals[i]
    elif kind == 1:
        for i in range(n):
            hgrid[i] = 0
    elif kind == 2:
        for i in range(n):
            var r = i // COLS
            var c = i % COLS
            var edge = (r == 0) or (r == ROWS - 1) or (c == 0) or (c == COLS - 1)
            hgrid[i] = 0 if edge else 1
    elif kind == 3:
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var roll = Int((rng_state >> 33) % 100)
            hgrid[i] = 1 if roll < 30 else 0
        hgrid[0] = 0
        hgrid[n - 1] = 0
    else:
        for i in range(n):
            var r = i // COLS
            hgrid[i] = 1 if r == ROWS // 2 else 0
    # host reference: plain BFS with a ring buffer (n cells max)
    var href = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.synchronize()
    var dist = ctx.enqueue_create_host_buffer[DType.int32](n)
    var queue = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    for i in range(n):
        dist[i] = -1
    var start = sr * COLS + sc
    var end = er * COLS + ec
    dist[start] = 0
    queue[0] = Int32(start)
    var qh: Int = 0
    var qt: Int = 1
    var result: Int = -1
    while qh < qt:
        var cell = Int(queue[qh])
        qh += 1
        var r = cell // COLS
        var c = cell % COLS
        for e in range(4):
            var nr = r
            var nc = c
            if e == 0:
                nr -= 1
            elif e == 1:
                nr += 1
            elif e == 2:
                nc -= 1
            else:
                nc += 1
            if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS:
                continue
            var ncell = nr * COLS + nc
            if hgrid[ncell] != 0:
                continue
            if dist[ncell] != -1:
                continue
            dist[ncell] = dist[cell] + 1
            if ncell == end:
                result = Int(dist[ncell])
                qh = qt + 1  # break out
                break
            queue[qt] = Int32(ncell)
            qt += 1
        if result != -1:
            break
    href[0] = Int32(result)
    # device path
    var dgrid = ctx.enqueue_create_buffer[DType.int32](n)
    var ddist = ctx.enqueue_create_buffer[DType.int32](n)
    var dchg = ctx.enqueue_create_buffer[DType.int32](n)
    var hneg = ctx.enqueue_create_host_buffer[DType.int32](n)
    var hzero = ctx.enqueue_create_host_buffer[DType.int32](n)
    var hchg = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    var SENT: Int32 = 1073741824                # 2^30 sentinel
    for i in range(n):
        hneg[i] = SENT
        hzero[i] = 0
    ctx.enqueue_copy(dst_buf=dgrid, src_buf=hgrid)
    ctx.enqueue_copy(dst_buf=ddist, src_buf=hneg)
    ctx.synchronize()
    hneg[start] = 0
    ctx.enqueue_copy(dst_buf=ddist, src_buf=hneg)
    ctx.synchronize()
    var got: Int = -1
    var iters: Int = 0
    while iters < n:
        ctx.enqueue_copy(dst_buf=dchg, src_buf=hzero)
        ctx.enqueue_function[relax_kernel](dgrid, ddist, Int32(ROWS),
            Int32(COLS), dchg, grid_dim=(n + 255) // 256, block_dim=256)
        ctx.enqueue_copy(dst_buf=hchg, src_buf=dchg)
        ctx.enqueue_copy(dst_buf=hneg, src_buf=ddist)
        ctx.synchronize()
        if hneg[end] != SENT and hneg[end] >= 0:
            got = Int(hneg[end])
            break
        var any = 0
        for i in range(n):
            if hchg[i] != 0:
                any = 1
                break
        if any == 0:
            break
        iters += 1
    var bad = 0 if got == Int(href[0]) else 1
    if bad > 0:
        print("  got ", got, " want ", href[0])
    print("case ", ROWS, "x", COLS, " kind=", kind, " ok (bad ", bad,
        ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 4](ctx, 0, 0, 0, 0, 3, 3):
        print("FAILED")
        return
    if not run_case[1, 64](ctx, 0, 1, 0, 0, 0, 63):
        print("FAILED")
        return
    if not run_case[7, 7](ctx, 0, 2, 0, 0, 6, 6):
        print("FAILED")
        return
    if not run_case[100, 100](ctx, 0x1111111, 3, 0, 0, 99, 99):
        print("FAILED")
        return
    if not run_case[50, 50](ctx, 0, 4, 0, 0, 49, 49):
        print("FAILED")
        return
    print("bfs-shortest-path mojo: all ok")
