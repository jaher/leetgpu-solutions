# Multi-LoRA Batched Linear (LeetGPU #133, medium) — Modular Mojo GPU
# kernels on the GB10. y_t = x_t W + scale·(x_t A_a) B_a (a >= 0),
# else x_t W. Two kernels:
#   base_kernel: thread per (t, n) — fp64 dot over K.
#   lora_kernel: thread per (t, n) — if a >= 0: z = Σ_r B[a,r,n] ·
#     xA[r] with xA[r] = Σ_k x[t,k]·A[a,k,r] (folded per thread; R ≤ 64
#     so the r-loop is cheap), y += scale·z.
# fp32 I/O, fp64 accumulation. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def base_kernel(x: Pointer[Float32, MutAnyOrigin],
                w: Pointer[Float32, MutAnyOrigin],
                y: Pointer[Float32, MutAnyOrigin],
                K: Int32, N: Int32, T: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T) * Int(N):
        var ti = t // Int(N)
        var n = t % Int(N)
        var acc: Float32 = 0.0
        var k: Int = 0
        while k < Int(K):
            acc += Float32(x.unsafe_offset(ti * Int(K) + k)[]) * \
                Float32(w.unsafe_offset(k * Int(N) + n)[])
            k += 1
        y.unsafe_offset(t)[] = Float32(acc)


def lora_kernel(x: Pointer[Float32, MutAnyOrigin],
                a: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                ids: Pointer[Int32, MutAnyOrigin],
                y: Pointer[Float32, MutAnyOrigin],
                K: Int32, N: Int32, R: Int32, scale: Float32, T: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(T) * Int(N):
        var ti = t // Int(N)
        var n = t % Int(N)
        var ad = Int(ids.unsafe_offset(ti)[])
        if ad >= 0:
            var acc: Float32 = 0.0
            var r: Int = 0
            while r < Int(R):
                var xA: Float32 = 0.0
                var k: Int = 0
                while k < Int(K):
                    xA += Float32(x.unsafe_offset(ti * Int(K) + k)[]) * \
                        Float32(a.unsafe_offset(ad * Int(K) * Int(R) +
                            k * Int(R) + r)[])
                    k += 1
                acc += Float32(b.unsafe_offset(ad * Int(R) * Int(N) +
                    r * Int(N) + n)[]) * xA
                r += 1
            var yv = Float32(y.unsafe_offset(t)[]) + scale * acc
            y.unsafe_offset(t)[] = Float32(yv)


def run_case[T: Int, K: Int, N: Int, R: Int, L: Int](
        ctx: DeviceContext, seed: UInt64, kind: Int,
        scale: Float64) raises -> Bool:
    # kind 0: statement example; 1: random mixed ids; 2: all -1
    comptime t_n = T
    comptime k_n = K
    comptime n_n = N
    comptime r_n = R
    comptime l_n = L
    var hx = ctx.enqueue_create_host_buffer[DType.float32](t_n * k_n)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](k_n * n_n)
    var ha = ctx.enqueue_create_host_buffer[DType.float32](l_n * k_n * r_n)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](l_n * r_n * n_n)
    var hid = ctx.enqueue_create_host_buffer[DType.int32](t_n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](t_n * n_n)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    if kind == 0:
        hx[0] = 1.0
        hx[1] = 2.0
        hx[2] = 3.0
        hx[3] = 4.0
        hx[4] = 1.0
        hx[5] = 1.0
        hw[0] = 1.0
        hw[3] = 1.0
        ha[0] = 1.0
        ha[3] = 1.0
        hb[0] = 1.0
        hb[1] = 1.0
        hb[2] = 1.0
        hb[3] = -1.0
        hid[0] = 0
        hid[1] = 1
        hid[2] = -1
    else:
        for i in range(t_n * k_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hx[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(k_n * n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hw[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(l_n * k_n * r_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ha[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(l_n * r_n * n_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
        for i in range(t_n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            if kind == 2:
                hid[i] = -1
            else:
                hid[i] = Int32((rng_state >> 33) % UInt64(l_n + 1)) - 1
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](t_n * n_n)
    ctx.synchronize()
    for t in range(t_n):
        for n in range(n_n):
            var acc: Float64 = 0.0
            for k in range(k_n):
                acc += Float64(hx[t * k_n + k]) * Float64(hw[k * n_n + n])
            href[t * n_n + n] = acc
        var ad = Int(hid[t])
        if ad >= 0:
            for r in range(r_n):
                var xA: Float64 = 0.0
                for k in range(k_n):
                    xA += Float64(hx[t * k_n + k]) * \
                        Float64(ha[ad * k_n * r_n + k * r_n + r])
                for n in range(n_n):
                    href[t * n_n + n] += scale * \
                        Float64(hb[ad * r_n * n_n + r * n_n + n]) * xA
    # device path
    var dx = ctx.enqueue_create_buffer[DType.float32](t_n * k_n)
    var dw = ctx.enqueue_create_buffer[DType.float32](k_n * n_n)
    var da = ctx.enqueue_create_buffer[DType.float32](l_n * k_n * r_n)
    var db = ctx.enqueue_create_buffer[DType.float32](l_n * r_n * n_n)
    var did = ctx.enqueue_create_buffer[DType.int32](t_n)
    var do_ = ctx.enqueue_create_buffer[DType.float32](t_n * n_n)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dw, src_buf=hw)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_copy(dst_buf=did, src_buf=hid)
    ctx.synchronize()
    ctx.enqueue_function[base_kernel](dx, dw, do_, Int32(k_n),
        Int32(n_n), Int32(t_n), grid_dim=(t_n * n_n + 255) // 256,
        block_dim=256)
    ctx.enqueue_function[lora_kernel](dx, da, db, did, do_, Int32(k_n),
        Int32(n_n), Int32(r_n), Float32(scale), Int32(t_n),
        grid_dim=(t_n * n_n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_buf=ho, src_buf=do_)
    ctx.synchronize()
    var bad = 0
    for i in range(t_n * n_n):
        var got = Float64(ho[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-3 + 1e-3 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case T=", t_n, " K=", k_n, " N=", n_n, " R=", r_n,
        " L=", l_n, " kind=", kind, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[3, 2, 2, 1, 2](ctx, 0, 0, 0.5):
        print("FAILED")
        return
    if not run_case[4, 8, 8, 2, 2](ctx, 0x1111111, 1, 0.1):
        print("FAILED")
        return
    if not run_case[4, 8, 8, 2, 2](ctx, 0x2222222, 2, 0.1):
        print("FAILED")
        return
    if not run_case[64, 64, 64, 4, 4](ctx, 0x3333333, 1, 0.05):
        print("FAILED")
        return
    print("multi-lora-batched-linear mojo: all ok")
