# Sorting (LeetGPU #15, hard) — Modular Mojo GPU kernels on the GB10.
# Ascending fp32, in-place, N up to 1M. LSD radix sort, four 8-bit
# digit passes over sign-magnitude uint32 keys — exact IEEE total
# order (-0.0 before +0.0), matching the CUDA harness's bitwise
# compare. Atomic-free stability (no atomics on this driver path):
# per pass, T=64 threads each own a strided range; each pass runs
#   count_kernel : per-thread 256-bin histogram -> hist[t*256 + d]
#   scan_kernel  : thread per digit computes run[t*256+d] (start
#                  offset of thread t for digit d) and base[d]
#                  (global exclusive digit prefix);
#   scatter_kernel: thread t walks its strided range in increasing
#     index order, pos = base[d] + run[t*256+d] + private_cnt[d]++
#     (private counters live in a (T,256) buffer row owned
#     exclusively by thread t) — index order within each thread and
#     disjoint digit ranges across threads => stable.
# Bit transforms: Mojo 1.2 has NO value-level bitcast (reinterpret_
# as_int32 / .bitcast[Int32] / transmute / SIMD.unsafe_bitcast all
# fail). The working primitive is POINTER punning:
# f_ptr.unsafe_bitcast[Int32]() returns a Pointer[Int32] over the
# same memory (unsafe_bitcast[T] retargets the POINTEE dtype —
# NOT Pointer[T], which wraps a pointer-to-pointer).
from std.math import frexp
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def f2u_kernel(f_ptr: Pointer[Float32, MutAnyOrigin],
               u_ptr: Pointer[Int32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var ip = f_ptr.unsafe_bitcast[Int32]()
        var b = ip.unsafe_offset(i)[]
        var uh = b >> 31                      # arithmetic: 0 or -1
        var ul = b & 2147483647
        var k: Int32
        if uh != 0:
            k = 2147483647 - ul               # ~b for negatives
        else:
            k = ul + (-2147483648)            # b | 2^31 (int32 wrap)
        u_ptr.unsafe_offset(i)[] = k


def u2f_kernel(u_ptr: Pointer[Int32, MutAnyOrigin],
               f_ptr: Pointer[Float32, MutAnyOrigin], N: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(N):
        var k = u_ptr.unsafe_offset(i)[]
        var kh = k >> 31                      # 0 or -1
        var kl = k & 2147483647
        var b: Int32
        if kh != 0:
            b = kl                            # k - 2^31
        else:
            b = -1 - kl                       # ~k
        var ip = f_ptr.unsafe_bitcast[Int32]()
        ip.unsafe_offset(i)[] = b


def count_kernel(u_ptr: Pointer[Int32, MutAnyOrigin],
                 hist: Pointer[Int32, MutAnyOrigin], N: Int32,
                 T: Int32, shift: Int32):
    # thread t owns the CONTIGUOUS chunk [t*chunk, (t+1)*chunk) —
    # strided ownership would rank same-digit elements by THREAD
    # order, not array order, breaking per-pass stability (observed:
    # [1,2,4,5,9,8] for T=2)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T):
        var chunk = (Int(N) + Int(T) - 1) // Int(T)
        var lo = t * chunk
        var hi = lo + chunk
        if hi > Int(N):
            hi = Int(N)
        # zero my hist row first (device buffers are UNINITIALIZED;
        # threads with empty ranges would otherwise leave garbage
        # that scan_kernel folds into run/base)
        var z: Int = 0
        while z < 256:
            hist.unsafe_offset(t * 256 + z)[] = 0
            z += 1
        var i = lo
        while i < hi:
            var d = Int((u_ptr.unsafe_offset(i)[] >> shift) & 255)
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


def scatter_kernel(u_ptr: Pointer[Int32, MutAnyOrigin],
                   o_ptr: Pointer[Int32, MutAnyOrigin],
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
            var k = u_ptr.unsafe_offset(i)[]
            var d = Int((k >> shift) & 255)
            var pos = base.unsafe_offset(d)[] + run.unsafe_offset(
                t * 256 + d)[] + cnt.unsafe_offset(t * 256 + d)[]
            o_ptr.unsafe_offset(Int(pos))[] = k
            cnt.unsafe_offset(t * 256 + d)[] += 1
            i += 1


# ---- host: IEEE SORT KEY via frexp decomposition (exact for fp32:
# 23-bit mantissa fits fp64). Returns the same sign-magnitude keys the
# device kernels compute: negatives ~bits, non-negatives bits|2^31.
def float_key(x: Float64) -> Int32:
    if x == 0.0:
        # -0.0 detected via reciprocal sign (IEEE compare can't)
        var r = 1.0 / x
        if r < 0.0:
            return 2147483647                 # ~0x80000000 = 0x7FFFFFFF
        return -2147483648                    # 0x80000000 (bits|2^31)
    if x < 0.0:
        var me = frexp(-x)
        var m = me[0]
        var e = Int(me[1])
        # denormals: frexp gives e < -126; the IEEE exponent field is
        # 0 (biased -126) with the mantissa scaled by 2^(e+126) —
        # exact since the scale is a power of two
        var ee = e
        var bits: Int32
        if ee < -126:
            # denormal: exponent field 0, mantissa = mm * 2^(e+126) *
            # 2^23 (exact — power-of-two scale)
            bits = Int32(m * 2.0 ** Float64(e + 126) * 8388608.0)
        else:
            var mant = (m - 0.5) * 2.0 * 8388608.0
            bits = Int32((ee + 126) * 8388608) + Int32(mant)
        # key = ~real_bits where real_bits = magnitude | 0x80000000:
        # ~ (magnitude + 2^31) = 0x7FFFFFFF - magnitude
        return 2147483647 - bits
    var me = frexp(x)
    var m = me[0]
    var e = Int(me[1])
    var ee = e
    var bits: Int32
    if ee < -126:
        bits = Int32(m * 2.0 ** Float64(e + 126) * 8388608.0)
    else:
        var mant = (m - 0.5) * 2.0 * 8388608.0
        bits = Int32((ee + 126) * 8388608) + Int32(mant)
    return bits + (-2147483648)                    # bits | 2^31


def run_case[N: Int](ctx: DeviceContext, seed: UInt64,
        kind: Int) raises -> Bool:
    # kind 0: statement example; 1: zeros/negatives/denormals;
    # 2: uniform random; 3: reverse-sorted; 4: all-equal
    comptime n = N
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    if kind == 0:
        hx[0] = 5.0
        hx[1] = 2.0
        hx[2] = 8.0
        hx[3] = 1.0
        hx[4] = 9.0
        hx[5] = 4.0
    elif kind == 1:
        hx[0] = 1e-38
        hx[1] = -1e-38
        hx[2] = 0.0
        hx[3] = -0.0
        hx[4] = 1.0
        hx[5] = -1.0
        hx[6] = 1e-40
        hx[7] = -1e-40
        hx[8] = 1e30
        for i in range(9, n):
            hx[i] = Float32(i % 7) - 3.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            var v = Float32((rng_state >> 33) % 2000001) / 1000.0 - 1000.0
            if kind == 3:
                hx[n - 1 - i] = v
            elif kind == 4:
                hx[i] = 3.14
            else:
                hx[i] = v
    # host reference: sort by IEEE key (insertion sort on the keys)
    var hkeys = ctx.enqueue_create_host_buffer[DType.int32](n)
    var href = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    for i in range(n):
        hkeys[i] = float_key(Float64(hx[i]))
        href[i] = hx[i]
    # insertion sort (href values + hkeys keys together, stable)
    for i in range(1, n):
        var kv = hkeys[i]
        var xv = href[i]
        var j = i - 1
        # keys must compare as UNSIGNED (positive floats have keys
        # >= 2^31 which are negative as Int32 — signed compare sorts
        # positives first). Use UInt32 comparison.
        while j >= 0 and UInt32(hkeys[j]) > UInt32(kv):
            hkeys[j + 1] = hkeys[j]
            href[j + 1] = href[j]
            j -= 1
        hkeys[j + 1] = kv
        href[j + 1] = xv
    # device path (T=64 threads, strided)
    comptime T = 64
    var du = ctx.enqueue_create_buffer[DType.int32](n)
    var dov = ctx.enqueue_create_buffer[DType.int32](n)
    var dhist = ctx.enqueue_create_buffer[DType.int32](T * 256)
    var drun = ctx.enqueue_create_buffer[DType.int32](T * 256)
    var dbase = ctx.enqueue_create_buffer[DType.int32](256)
    var dcnt = ctx.enqueue_create_buffer[DType.int32](T * 256)
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.synchronize()
    ctx.enqueue_function[f2u_kernel](dx, du, Int32(n),
        grid_dim=(n + 255) // 256, block_dim=256)

    var src = du
    var dst = dov
    var pnum: Int = 0
    while pnum < 4:
        var shift = pnum * 8
        ctx.enqueue_function[count_kernel](src, dhist, Int32(n), Int32(T),
            Int32(shift), grid_dim=(T + 255) // 256, block_dim=256)
        ctx.enqueue_function[scan_kernel](dhist, drun, dbase, Int32(T),
            grid_dim=1, block_dim=256)
        ctx.enqueue_function[scatter_kernel](src, dst, drun, dbase, dcnt,
            Int32(n), Int32(T), Int32(shift), grid_dim=(T + 255) // 256,
            block_dim=256)
        var tmp = src
        src = dst
        dst = tmp
        pnum += 1
    ctx.enqueue_function[u2f_kernel](src, dx, Int32(n),
        grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=dx)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var gb = Float64(ho[i])
        var wb = Float64(href[i])
        # bitwise compare via the same key transform
        if float_key(gb) != float_key(wb):
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", ho[i], " want ", href[i])
    print("case N=", n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[6](ctx, 0, 0):
        print("FAILED")
        return
    if not run_case[9](ctx, 0x1111111, 1):
        print("FAILED")
        return
    if not run_case[64](ctx, 0x2222222, 2):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0x3333333, 2):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0x4444444, 3):
        print("FAILED")
        return
    if not run_case[1000](ctx, 0x5555555, 4):
        print("FAILED")
        return
    print("sorting mojo: all ok")
