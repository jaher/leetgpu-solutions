# Connected components (LeetGPU #79) — Modular Mojo GPU kernel on the
# GB10. NO atomics on this driver path (three prior solutions probed the
# same), so this is label propagation (min-label diffusion) over a CSR
# adjacency built host-side per case: kernel gathers
# min(labels[neighbors]) per vertex from the OLD labels into NEW; host
# loops until no label changes (per-block changed slots + host fold),
# then a full path-compression pass. Converges in O(diameter) rounds
# (random graphs: tiny; the path self-check: 1000 rounds of trivial
# work). Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


def gather_kernel(labels: Pointer[Int32, MutAnyOrigin],
                  newlab: Pointer[Int32, MutAnyOrigin],
                  rowptr: Pointer[Int32, MutAnyOrigin],
                  cols: Pointer[Int32, MutAnyOrigin],
                  n: Int32):
    # one thread per vertex: newlab[v] = min(labels[v], labels of neighbors)
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v < Int(n):
        var mn = labels.unsafe_offset(v)[]
        var s = rowptr.unsafe_offset(v)[]
        var e = rowptr.unsafe_offset(v + 1)[]
        var i = s
        while i < e:
            var l = labels.unsafe_offset(cols.unsafe_offset(i)[])[]
            if l < mn:
                mn = l
            i += 1
        newlab.unsafe_offset(v)[] = mn


def changed_kernel(oldlab: Pointer[Int32, MutAnyOrigin],
                   newlab: Pointer[Int32, MutAnyOrigin],
                   slots: Pointer[Int32, MutAnyOrigin],
                   n: Int32):
    # per-lane changed slots for the host fold (no atomics)
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var lane = Int(thread_idx.x)
    var pid = Int(block_idx.x)
    var ch: Int32 = 0
    if v < Int(n):
        if oldlab.unsafe_offset(v)[] != newlab.unsafe_offset(v)[]:
            ch = 1
    slots.unsafe_offset(pid * Int(block_dim.x) + lane)[] = ch


def run_case[n: Int, m: Int](ctx: DeviceContext, seed: UInt64,
        mode: Int) raises -> Bool:
    var hs = ctx.enqueue_create_host_buffer[DType.int32](m)
    var hd = ctx.enqueue_create_host_buffer[DType.int32](m)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if mode == 0:
        for e in range(m):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hs[e] = Int32((rng_state >> 33) % UInt64(n))
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hd[e] = Int32((rng_state >> 33) % UInt64(n))
    elif mode == 1:
        for e in range(m):
            hs[e] = Int32(e)
            hd[e] = Int32(e + 1)
    else:
        hs[0] = 0
        hd[0] = 0
        for e in range(m):
            hs[e] = 0
            hd[e] = Int32(e + 1)
    # host CSR build (undirected: both directions), dedup not needed
    var deg = ctx.enqueue_create_host_buffer[DType.int32](n + 1)
    ctx.synchronize()
    for i in range(n + 1):
        deg[i] = 0
    for e in range(m):
        deg[Int(hs[e]) + 1] += 1
        deg[Int(hd[e]) + 1] += 1
    for i in range(n):
        deg[i + 1] += deg[i]
    var nnz = Int(deg[n])
    var cols = ctx.enqueue_create_host_buffer[DType.int32](nnz)
    var fill = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    for i in range(n):
        fill[i] = deg[i]
    for e in range(m):
        var ui = Int(hs[e])
        var vi = Int(hd[e])
        cols[Int(fill[ui])] = hd[e]
        fill[ui] += 1
        cols[Int(fill[vi])] = hs[e]
        fill[vi] += 1
    var dlab = ctx.enqueue_create_buffer[DType.int32](n)
    var dnew = ctx.enqueue_create_buffer[DType.int32](n)
    var drow = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var dcols = ctx.enqueue_create_buffer[DType.int32](nnz)
    comptime slots_n = ceildiv(n, 256) * 256
    var dslots = ctx.enqueue_create_buffer[DType.int32](slots_n)
    ctx.enqueue_copy(dst_buf=drow, src_buf=deg)
    ctx.enqueue_copy(dst_buf=dcols, src_buf=cols)
    # init labels = identity
    var hlab = ctx.enqueue_create_host_buffer[DType.int32](n)
    var hslots = ctx.enqueue_create_host_buffer[DType.int32](slots_n)
    ctx.synchronize()
    for i in range(n):
        hlab[i] = Int32(i)
    ctx.enqueue_copy(dst_buf=dlab, src_buf=hlab)
    ctx.synchronize()
    var rounds: Int = 0
    while True:
        ctx.enqueue_function[gather_kernel](dlab, dnew, drow, dcols, Int32(n),
            grid_dim=ceildiv(n, 256), block_dim=256)
        ctx.enqueue_function[changed_kernel](dlab, dnew, dslots, Int32(n),
            grid_dim=ceildiv(n, 256), block_dim=256)
        ctx.enqueue_copy(dst_buf=hslots, src_buf=dslots)
        var htmp = ctx.enqueue_create_host_buffer[DType.int32](n)
        ctx.enqueue_copy(dst_buf=htmp, src_buf=dnew)
        ctx.synchronize()
        # swap: lab <- new
        ctx.enqueue_copy(dst_buf=dlab, src_buf=dnew)
        ctx.synchronize()
        var any_chg = 0
        for i in range(slots_n):
            if Int(hslots[i]) != 0:
                any_chg = 1
        rounds += 1
        if any_chg == 0:
            break
    # download and full path-compress on host
    ctx.enqueue_copy(dst_buf=hlab, src_buf=dlab)
    ctx.synchronize()
    for i in range(n):
        var x = i
        while Int(hlab[x]) != x:
            x = Int(hlab[x])
        hlab[i] = Int32(x)
    # host DSU reference
    var p = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    for i in range(n):
        p[i] = Int32(i)
    for e in range(m):
        var u = Int(hs[e])
        var v = Int(hd[e])
        while Int(p[u]) != u:
            p[u] = p[Int(p[u])]
            u = Int(p[u])
        while Int(p[v]) != v:
            p[v] = p[Int(p[v])]
            v = Int(p[v])
        if u < v:
            p[v] = Int32(u)
        elif v < u:
            p[u] = Int32(v)
    var bad = 0
    for i in range(n):
        var x = i
        while Int(p[x]) != x:
            x = Int(p[x])
        if Int(hlab[i]) != x:
            bad += 1
            if bad <= 3:
                print("  v=", i, " got ", hlab[i], " want ", x)
    print("case N=", n, " M=", m, " mode=", mode, " rounds=", rounds,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[5, 3](ctx, 0x1111111, 2):
        print("FAILED")
        return
    if not run_case[1000, 999](ctx, 0x2222222, 1):
        print("FAILED")
        return
    if not run_case[500, 499](ctx, 0x3333333, 2):
        print("FAILED")
        return
    if not run_case[50000, 200000](ctx, 0x4444444, 0):
        print("FAILED")
        return
    print("connected-components mojo: all ok")
