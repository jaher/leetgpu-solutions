# Speculative Tree Attention (LeetGPU #132, hard) — Modular Mojo GPU
# kernel on the GB10. Tree-decode verification attention: node i
# attends to the P context tokens plus its root-to-node ancestor chain
# A(i) = [i, parents[i], parents[parents[i]], ...] down to -1 (parents
# are strictly decreasing so the walk terminates); stable softmax over
# the union. Thread per (i, h, d) with deterministic redundancy: every
# thread recomputes all scores (max pass, then z pass with V-lane
# accumulation), re-walking the chain in each pass — no local arrays
# (InlineArray unavailable in Mojo 1.2). Context positions first, then
# chain nodes. fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from std.math import exp, sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def treeattn_kernel(q: Pointer[Float32, MutAnyOrigin],
                    kc: Pointer[Float32, MutAnyOrigin],
                    vc: Pointer[Float32, MutAnyOrigin],
                    kt: Pointer[Float32, MutAnyOrigin],
                    vt: Pointer[Float32, MutAnyOrigin],
                    par: Pointer[Int32, MutAnyOrigin],
                    o: Pointer[Float32, MutAnyOrigin],
                    T: Int32, P: Int32, H: Int32, D: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T) * Int(H) * Int(D):
        var d = t % Int(D)
        var h = (t // Int(D)) % Int(H)
        var i = t // (Int(D) * Int(H))
        var scale = 1.0 / sqrt(Float32(D))
        var base = (i * Int(H) + h) * Int(D)
        # pass 1: max over the P context positions then the chain
        var mx: Float32 = -1e30
        var s: Int = 0
        while s < Int(P):
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float32(q.unsafe_offset(base + e)[]) * \
                    Float32(kc.unsafe_offset(
                        (s * Int(H) + h) * Int(D) + e)[])
                e += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            s += 1
        # the chain starts at node i itself, then the parent walk
        var p = i
        var steps: Int = 0
        while p >= 0 and steps < Int(T):
            var acc: Float32 = 0.0
            var e: Int = 0
            while e < Int(D):
                acc += Float32(q.unsafe_offset(base + e)[]) * \
                    Float32(kt.unsafe_offset(
                        (p * Int(H) + h) * Int(D) + e)[])
                e += 1
            var sc = acc * scale
            if sc > mx:
                mx = sc
            p = Int(par.unsafe_offset(p)[])
            steps += 1
        # pass 2: z + this thread's V lane; context then chain
        var z: Float32 = 0.0
        var acc2: Float32 = 0.0
        var s2: Int = 0
        while s2 < Int(P):
            var acc: Float32 = 0.0
            var e2: Int = 0
            while e2 < Int(D):
                acc += Float32(q.unsafe_offset(base + e2)[]) * \
                    Float32(kc.unsafe_offset(
                        (s2 * Int(H) + h) * Int(D) + e2)[])
                e2 += 1
            var w = exp(acc * scale - mx)
            z += w
            acc2 += w * Float32(vc.unsafe_offset(
                (s2 * Int(H) + h) * Int(D) + d)[])
            s2 += 1
        var p2 = i
        var steps2: Int = 0
        while p2 >= 0 and steps2 < Int(T):
            var acc: Float32 = 0.0
            var e2: Int = 0
            while e2 < Int(D):
                acc += Float32(q.unsafe_offset(base + e2)[]) * \
                    Float32(kt.unsafe_offset(
                        (p2 * Int(H) + h) * Int(D) + e2)[])
                e2 += 1
            var w = exp(acc * scale - mx)
            z += w
            acc2 += w * Float32(vt.unsafe_offset(
                (p2 * Int(H) + h) * Int(D) + d)[])
            p2 = Int(par.unsafe_offset(p2)[])
            steps2 += 1
        o.unsafe_offset(base + d)[] = Float32(acc2 / z)


def run_case[T: Int, P: Int, H: Int, D: Int](ctx: DeviceContext,
                                             seed: UInt64,
                                             kind: Int) raises -> Bool:
    # kind 0: statement example; 1: chain tree; 2: star; 3: moderate
    comptime t_n = T
    comptime p_n = P
    comptime h_n = H
    comptime d_n = D
    var hq = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n * d_n)
    var hkc = ctx.enqueue_create_host_buffer[DType.float32](p_n * h_n * d_n)
    var hvc = ctx.enqueue_create_host_buffer[DType.float32](p_n * h_n * d_n)
    var hkt = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n * d_n)
    var hvt = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n * d_n)
    var hpar = ctx.enqueue_create_host_buffer[DType.int32](t_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n * d_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        # statement example: T=3, P=1, H=1, D=2
        # Q = [[1,0],[0,1],[1,1]], Kc=[[1,0]], Vc=[[1,2]]
        # Kt=[[0,1],[1,1],[0,0]], Vt=[[3,0],[0,3],[2,2]], par=[-1,0,0]
        hq[0] = 1.0
        hq[1] = 0.0
        hq[2] = 0.0
        hq[3] = 1.0
        hq[4] = 1.0
        hq[5] = 1.0
        hkc[0] = 1.0
        hkc[1] = 0.0
        hvc[0] = 1.0
        hvc[1] = 2.0
        hkt[0] = 0.0
        hkt[1] = 1.0
        hkt[2] = 1.0
        hkt[3] = 1.0
        hkt[4] = 0.0
        hkt[5] = 0.0
        hvt[0] = 3.0
        hvt[1] = 0.0
        hvt[2] = 0.0
        hvt[3] = 3.0
        hvt[4] = 2.0
        hvt[5] = 2.0
        hpar[0] = -1
        hpar[1] = 0
        hpar[2] = 0
    else:
        for x in range(t_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hq[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(p_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hkc[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(p_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvc[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(t_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hkt[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for x in range(t_n * h_n * d_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hvt[x] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        if kind == 1:
            # chain: parents = [-1, 0, 1, ..., T-2]
            for x in range(t_n):
                hpar[x] = Int32(x) - 1
        elif kind == 2:
            # star: all -1
            for x in range(t_n):
                hpar[x] = -1
        else:
            # moderate: -1 every 3rd node, else parent (i-1)//2
            for x in range(t_n):
                if x % 3 == 0:
                    hpar[x] = -1
                else:
                    hpar[x] = Int32((x - 1) // 2)
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](
        t_n * h_n * d_n)
    var chains = ctx.enqueue_create_host_buffer[DType.int32](
        t_n * (t_n + 1))
    var clen = ctx.enqueue_create_host_buffer[DType.int32](t_n)
    ctx.synchronize()
    for i in range(t_n):
        clen[i] = 1
        chains[i * (t_n + 1)] = Int32(i)
        var p = Int(hpar[i])
        while p >= 0:
            chains[i * (t_n + 1) + Int(clen[i])] = Int32(p)
            clen[i] += 1
            p = Int(hpar[p])
    for i in range(t_n):
        for h in range(h_n):
            # scores over context + chain
            var mx: Float64 = -1e30
            for s in range(p_n):
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hq[(i * h_n + h) * d_n + e]) * \
                        Float64(hkc[(s * h_n + h) * d_n + e])
                var sc = acc / sqrt(Float64(d_n))
                if sc > mx:
                    mx = sc
            for ci in range(Int(clen[i])):
                var jj = Int(chains[i * (t_n + 1) + ci])
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hq[(i * h_n + h) * d_n + e]) * \
                        Float64(hkt[(jj * h_n + h) * d_n + e])
                var sc = acc / sqrt(Float64(d_n))
                if sc > mx:
                    mx = sc
            var z: Float64 = 0.0
            var accd = ctx.enqueue_create_host_buffer[DType.float64](d_n)
            ctx.synchronize()
            for e in range(d_n):
                accd[e] = 0.0
            for s in range(p_n):
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hq[(i * h_n + h) * d_n + e]) * \
                        Float64(hkc[(s * h_n + h) * d_n + e])
                var w = exp(acc / sqrt(Float64(d_n)) - mx)
                z += w
                for e in range(d_n):
                    accd[e] += w * Float64(hvc[(s * h_n + h) * d_n + e])
            for ci in range(Int(clen[i])):
                var jj = Int(chains[i * (t_n + 1) + ci])
                var acc: Float64 = 0.0
                for e in range(d_n):
                    acc += Float64(hq[(i * h_n + h) * d_n + e]) * \
                        Float64(hkt[(jj * h_n + h) * d_n + e])
                var w = exp(acc / sqrt(Float64(d_n)) - mx)
                z += w
                for e in range(d_n):
                    accd[e] += w * Float64(hvt[(jj * h_n + h) * d_n + e])
            for e in range(d_n):
                href[(i * h_n + h) * d_n + e] = accd[e] / z
    # device path
    var dq = ctx.enqueue_create_buffer[DType.float32](t_n * h_n * d_n)
    var dkc = ctx.enqueue_create_buffer[DType.float32](p_n * h_n * d_n)
    var dvc = ctx.enqueue_create_buffer[DType.float32](p_n * h_n * d_n)
    var dkt = ctx.enqueue_create_buffer[DType.float32](t_n * h_n * d_n)
    var dvt = ctx.enqueue_create_buffer[DType.float32](t_n * h_n * d_n)
    var dpar = ctx.enqueue_create_buffer[DType.int32](t_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](t_n * h_n * d_n)
    var hz = ctx.enqueue_create_host_buffer[DType.float32](t_n * h_n * d_n)
    ctx.synchronize()
    for x in range(t_n * h_n * d_n):
        hz[x] = 0.0
    ctx.enqueue_copy(dst_buf=dq, src_buf=hq)
    ctx.enqueue_copy(dst_buf=dkc, src_buf=hkc)
    ctx.enqueue_copy(dst_buf=dvc, src_buf=hvc)
    ctx.enqueue_copy(dst_buf=dkt, src_buf=hkt)
    ctx.enqueue_copy(dst_buf=dvt, src_buf=hvt)
    ctx.enqueue_copy(dst_buf=dpar, src_buf=hpar)
    ctx.enqueue_copy(dst_buf=do_, src_buf=hz)
    ctx.synchronize()
    var tot = t_n * h_n * d_n
    ctx.enqueue_function[treeattn_kernel](dq, dkc, dvc, dkt, dvt, dpar,
        do_, Int32(t_n), Int32(p_n), Int32(h_n), Int32(d_n),
        grid_dim=(tot + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for x in range(t_n * h_n * d_n):
        var got = Float64(ho[x])
        var want = href[x]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", x, "] got ", got, " want ", want)
    print("case T=", t_n, " P=", p_n, " H=", h_n, " D=", d_n, " kind=",
        kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    # statement example
    if not run_case[3, 1, 1, 2](ctx, 0, 0):
        print("FAILED")
        return
    # P=1, T=1
    if not run_case[1, 1, 2, 8](ctx, 0x132132132, 2):
        print("FAILED")
        return
    # chain tree
    if not run_case[8, 16, 4, 16](ctx, 0x232232232, 1):
        print("FAILED")
        return
    # star
    if not run_case[8, 16, 4, 16](ctx, 0x332233223, 2):
        print("FAILED")
        return
    # moderate
    if not run_case[16, 128, 8, 64](ctx, 0x432234322, 3):
        print("FAILED")
        return
    print("speculative-tree-attention mojo: all ok")
