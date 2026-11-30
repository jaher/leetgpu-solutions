# Radix sort (LeetGPU #36, hard) — Modular Mojo GPU kernels on the
# GB10. Four 8-bit LSD passes over bare uint32 keys, atomic-free
# (the sorting #15 design): per pass,
#   count_kernel : thread t owns the CONTIGUOUS chunk
#     [t*chunk, (t+1)*chunk) and fills its 256-bin histogram row
#     (zeroed first — device buffers are uninitialized).
#   scan_kernel  : thread per digit computes run[t*256+d] (chunk
#     prefix) and thread 0 folds base[d] (global exclusive digit
#     prefix).
#   scatter_kernel: thread t walks ITS chunk in increasing index
#     order, pos = base[d] + run[t*256+d] + cnt[t*256+d]++ —
#     contiguous chunks make array order = (thread order, within-
#     thread order), which is exactly the per-pass stability LSD
#     radix requires (the #15 strided-ownership lesson).
# Keys pass through bit-exact as Int32 (shifts/masks only).
# Mojo 1.2.0, max.gpu. NO atomics.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def count_kernel(src: Pointer[Int32, MutAnyOrigin],
                 hist: Pointer[Int32, MutAnyOrigin], N: Int32,
                 T: Int32, shift: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T):
        var chunk = (Int(N) + Int(T) - 1) // Int(T)
        var lo = t * chunk
        var hi = lo + chunk
        if hi > Int(N):
            hi = Int(N)
        var z: Int = 0
        while z < 256:
            hist.unsafe_offset(t * 256 + z)[] = 0
            z += 1
        var i = lo
        while i < hi:
            var d = Int((src.unsafe_offset(i)[] >> shift) & 255)
            hist.unsafe_offset(t * 256 + d)[] += 1
            i += 1


def scan_kernel(hist: Pointer[Int32, MutAnyOrigin],
                run: Pointer[Int32, MutAnyOrigin],
                base: Pointer[Int32, MutAnyOrigin], T: Int32):
    var d = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if d < 256:
        var acc: Int32 = 0
        var t: Int = 0
        while t < Int(T):
            run.unsafe_offset(t * 256 + d)[] = acc
            acc += hist.unsafe_offset(t * 256 + d)[]
            t += 1
    if d == 0:
        var r: Int32 = 0
        var dd: Int = 0
        while dd < 256:
            base.unsafe_offset(dd)[] = r
            var t: Int = 0
            while t < Int(T):
                r += hist.unsafe_offset(t * 256 + dd)[]
                t += 1
            dd += 1


def scatter_kernel(src: Pointer[Int32, MutAnyOrigin],
                   dst: Pointer[Int32, MutAnyOrigin],
                   run: Pointer[Int32, MutAnyOrigin],
                   base: Pointer[Int32, MutAnyOrigin],
                   cnt: Pointer[Int32, MutAnyOrigin],
                   N: Int32, T: Int32, shift: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T):
        var chunk = (Int(N) + Int(T) - 1) // Int(T)
        var lo = t * chunk
        var hi = lo + chunk
        if hi > Int(N):
            hi = Int(N)
        var d0: Int = 0
        while d0 < 256:
            cnt.unsafe_offset(t * 256 + d0)[] = 0
            d0 += 1
        var i = lo
        while i < hi:
            var k = src.unsafe_offset(i)[]
            var d = Int((k >> shift) & 255)
            var pos = base.unsafe_offset(d)[] + run.unsafe_offset(
                t * 256 + d)[] + cnt.unsafe_offset(t * 256 + d)[]
            dst.unsafe_offset(Int(pos))[] = k
            cnt.unsafe_offset(t * 256 + d)[] += 1
            i += 1


def run_case[N: Int](ctx: DeviceContext, seed: UInt64, kind: Int) raises -> Bool:
    # kind 0: statement examples; 1: extremes; 2: uniform random;
    # 3: clustered low-entropy
    comptime n = N
    var hin = ctx.enqueue_create_host_buffer[DType.int32](n)
    var hout = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    if kind == 0:
        var vals = ctx.enqueue_create_host_buffer[DType.int32](15)
        ctx.synchronize()
        vals[0] = 170
        vals[1] = 45
        vals[2] = 75
        vals[3] = 90
        vals[4] = 2
        vals[5] = 802
        vals[6] = 24
        vals[7] = 66
        vals[8] = 1
        vals[9] = 4
        vals[10] = 1
        vals[11] = 3
        vals[12] = 555
        vals[13] = 1000
        vals[14] = 2
        for i in range(n):
            hin[i] = vals[i]
    elif kind == 1:
        var vals = ctx.enqueue_create_host_buffer[DType.int32](7)
        ctx.synchronize()
        vals[0] = -1                       # 0xFFFFFFFF
        vals[1] = 0
        vals[2] = 0
        vals[3] = -1
        vals[4] = -2147483648              # 0x80000000
        vals[5] = 1
        vals[6] = 2147483647               # 0x7FFFFFFF
        for i in range(n):
            hin[i] = vals[i % 7]
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            if kind == 2:
                hin[i] = Int32(rng_state >> 33)
            else:
                hin[i] = Int32((rng_state >> 33) % 256)
    # host reference: counting sort by byte via the key transform
    # (0xFFFFFFFF - style keys are just ints here — sort signed int32
    # by UNSIGNED order: transform u = k XOR 0x80000000, counting sort
    # on the 4 bytes, transform back)
    var href = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    var ukeys = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    # raw int32 keys; digit extraction (k >> shift) & 255 yields the
    # true byte regardless of sign (arithmetic >> then mask), so an
    # LSD pass over raw keys sorts in UNSIGNED key order — no XOR
    # sign-flip (that would convert to signed order, wrong here)
    for i in range(n):
        ukeys[i] = hin[i]
    var tmp = ctx.enqueue_create_host_buffer[DType.int32](n)
    ctx.synchronize()
    var src_buf = ukeys
    var dst_buf = tmp
    var p: Int = 0
    while p < 4:
        var shift = Int32(p * 8)
        var cnt = ctx.enqueue_create_host_buffer[DType.int32](256)
        ctx.synchronize()
        for d in range(256):
            cnt[d] = 0
        for i in range(n):
            var d = Int((src_buf[i] >> shift) & 255)
            cnt[d] += 1
        var acc: Int32 = 0
        for d in range(256):
            var c = cnt[d]
            cnt[d] = acc
            acc += c
        for i in range(n):
            var d = Int((src_buf[i] >> shift) & 255)
            var slot = Int(cnt[d])
            dst_buf[slot] = src_buf[i]
            cnt[d] += 1
        var t2 = src_buf
        src_buf = dst_buf
        dst_buf = t2
        p += 1
    for i in range(n):
        href[i] = src_buf[i]
    # device path
    comptime T = 64
    var dsrc = ctx.enqueue_create_buffer[DType.int32](n)
    var ddst = ctx.enqueue_create_buffer[DType.int32](n)
    var dhist = ctx.enqueue_create_buffer[DType.int32](T * 256)
    var drun = ctx.enqueue_create_buffer[DType.int32](T * 256)
    var dbase = ctx.enqueue_create_buffer[DType.int32](256)
    var dcnt = ctx.enqueue_create_buffer[DType.int32](T * 256)
    ctx.enqueue_copy(dst_buf=dsrc, src_buf=hin)
    ctx.synchronize()
    var s = dsrc
    var d = ddst
    var pnum: Int = 0
    while pnum < 4:
        var shift = pnum * 8
        ctx.enqueue_function[count_kernel](s, dhist, Int32(n), Int32(T),
            Int32(shift), grid_dim=(T + 255) // 256, block_dim=256)
        ctx.enqueue_function[scan_kernel](dhist, drun, dbase, Int32(T),
            grid_dim=1, block_dim=256)
        ctx.enqueue_function[scatter_kernel](s, d, drun, dbase, dcnt,
            Int32(n), Int32(T), Int32(shift), grid_dim=(T + 255) // 256,
            block_dim=256)
        var tmp2 = s
        s = d
        d = tmp2
        pnum += 1
    ctx.enqueue_copy(dst_buf=hout, src_buf=s)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        if hout[i] != href[i]:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", hout[i], " want ", href[i])
    print("case N=", n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[15](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[7](ctx, 0, 1):
        print("FAILED")
        return
    if not run_case[4097](ctx, 0x1111111, 2):
        print("FAILED")
        return
    if not run_case[10000](ctx, 0x2222222, 2):
        print("FAILED")
        return
    if not run_case[10000](ctx, 0x3333333, 3):
        print("FAILED")
        return
    print("radix-sort mojo: all ok")
