# INT4 Weight-Only Quantized MatMul (LeetGPU #81) — Modular Mojo GPU
# kernel on the GB10. W4A16: y (M,N) fp16 = x (M,K) fp16 @ dequant(w_q,
# scales)^T. w_q (N, K/2) uint8: HIGH nibble = even k, LOW = odd k,
# value = nibble - 8; group scale scales[n, k // G]. One thread per
# (m, n-block): fp64 accumulate, fp16 store. Mojo 1.2.0, max.gpu
# (no atomics needed — every output element has one owner).
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def int4_gemm_kernel(x: Pointer[Float32, MutAnyOrigin],
                     wq: Pointer[UInt8, MutAnyOrigin],
                     sc: Pointer[Float32, MutAnyOrigin],
                     y: Pointer[Float32, MutAnyOrigin],
                     M: Int32, N: Int32, K: Int32, G: Int32):
    # x/wq/sc arrive widened to fp32 (x, scales) / raw bytes (wq);
    # y accumulates in fp64 via this kernel's local acc then stores fp32
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nb = Int(block_idx.y)   # n-block of 8
    if m < Int(M):
        var nd = Int(K) // 2
        var nsc = Int(K) // Int(G)
        var n0 = nb * 8
        var n1 = n0 + 8
        if n1 > Int(N):
            n1 = Int(N)
        var n = n0
        while n < n1:
            var acc: Float64 = 0.0
            var k: Int = 0
            while k < Int(K):
                var byte = Int(wq.unsafe_offset(n * nd + k // 2)[])
                var nib: Int
                if k % 2 == 0:
                    nib = (byte >> 4) & 0xF
                else:
                    nib = byte & 0xF
                var w = Float64(nib - 8) * Float64(
                    sc.unsafe_offset(n * nsc + k // Int(G))[])
                acc += Float64(x.unsafe_offset(m * Int(K) + k)[]) * w
                k += 1
            y.unsafe_offset(m * Int(N) + n)[] = Float32(acc)
            n += 1


def run_case[M: Int, N: Int, K: Int, G: Int](ctx: DeviceContext,
        seed: UInt64) raises -> Bool:
    comptime nx = M * K
    comptime nwq = N * (K // 2)
    comptime nsc = N * (K // G)
    comptime ny = M * N
    var hx = ctx.enqueue_create_host_buffer[DType.float32](nx)
    var hwq = ctx.enqueue_create_host_buffer[DType.uint8](nwq)
    var hsc = ctx.enqueue_create_host_buffer[DType.float32](nsc)
    var hy = ctx.enqueue_create_host_buffer[DType.float32](ny)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(nx):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hx[i] = Float32((rng_state >> 33) % 4000) / 1000.0 - 2.0
    for i in range(nwq):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var hi = Int((rng_state >> 33) % 16)
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        var lo = Int((rng_state >> 33) % 16)
        hwq[i] = UInt8(hi * 16 + lo)
    for i in range(nsc):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hsc[i] = Float32((rng_state >> 33) % 90) / 1000.0 + 0.01
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](ny)
    ctx.synchronize()
    for m in range(M):
        for n in range(N):
            var acc: Float64 = 0.0
            for k in range(K):
                var byte = Int(hwq[n * (K // 2) + k // 2])
                var nib: Int
                if k % 2 == 0:
                    nib = (byte >> 4) & 0xF
                else:
                    nib = byte & 0xF
                acc += Float64(hx[m * K + k]) * Float64(nib - 8) * Float64(
                    hsc[n * (K // G) + k // G])
            href[m * N + n] = acc
    var dx = ctx.enqueue_create_buffer[DType.float32](nx)
    var dwq = ctx.enqueue_create_buffer[DType.uint8](nwq)
    var dsc = ctx.enqueue_create_buffer[DType.float32](nsc)
    var dy = ctx.enqueue_create_buffer[DType.float32](ny)
    ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
    ctx.enqueue_copy(dst_buf=dwq, src_buf=hwq)
    ctx.enqueue_copy(dst_buf=dsc, src_buf=hsc)
    ctx.synchronize()
    comptime ntb = ceildiv(N, 8)
    ctx.enqueue_function[int4_gemm_kernel](dx, dwq, dsc, dy, Int32(M),
        Int32(N), Int32(K), Int32(G), grid_dim=(M, ntb), block_dim=256)
    ctx.enqueue_copy(dst_buf=hy, src_buf=dy)
    ctx.synchronize()
    var bad = 0
    for i in range(ny):
        var got = Float64(hy[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var tol = 0.05 + 0.01 * (want if want > 0 else -want)
        if diff > tol:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case ", M, "x", N, "x", K, " g=", G, " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1, 4, 2](ctx, 0x1111111):
        print("FAILED")
        return
    if not run_case[2, 3, 8, 4](ctx, 0x2222222):
        print("FAILED")
        return
    if not run_case[16, 16, 32, 8](ctx, 0x3333333):
        print("FAILED")
        return
    if not run_case[64, 64, 128, 128](ctx, 0x4444444):
        print("FAILED")
        return
    if not run_case[128, 256, 256, 64](ctx, 0x5555555):
        print("FAILED")
        return
    print("int4-matmul mojo: all ok")
