# Sparse x dense matmul (LeetGPU #75) — Modular Mojo GPU kernel on the
# GB10. C = A·B, A dense-stored (M,N) with ~2/3 zeros, B dense (N,K).
# One thread per (i, j) output cell; the N loop multiplies A[i,k]*B[k,j]
# unconditionally (multiplying by an exact-zero A entry is free vs the
# branch and identical numerically). fp32 MAC. Mojo 1.2.0, max.gpu.
from max.gpu.host import DeviceContext
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx


def spmm_kernel(a: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                c: Pointer[Float32, MutAnyOrigin],
                m: Int32, n: Int32, k: Int32):
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var i = Int(block_idx.y) * Int(block_dim.y) + Int(thread_idx.y)
    if i < Int(m) and j < Int(k):
        var acc: Float32 = Float32(0.0)
        for kk in range(Int(n)):
            acc += a.unsafe_offset(i * Int(n) + kk)[] * b.unsafe_offset(kk * Int(k) + j)[]
        c.unsafe_offset(i * Int(k) + j)[] = acc


def run_case[m: Int, n: Int, kk_: Int](ctx: DeviceContext, seed: UInt64,
        density_pct: Int) raises -> Bool:
    comptime na = m * n
    comptime nb = n * kk_
    comptime nc = m * kk_
    var ha = ctx.enqueue_create_host_buffer[DType.float32](na)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](nb)
    ctx.synchronize()
    var rng_state: UInt64 = seed
    for i in range(na):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        if Int((rng_state >> 33) % 100) < density_pct:
            ha[i] = Float32((rng_state >> 11) % 2000) / 100.0 - 10.0
        else:
            ha[i] = Float32(0.0)
    for i in range(nb):
        rng_state = rng_state * 6364136223846793005 + 1442695040888963407
        hb[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
    var da = ctx.enqueue_create_buffer[DType.float32](na)
    var db = ctx.enqueue_create_buffer[DType.float32](nb)
    var dc = ctx.enqueue_create_buffer[DType.float32](nc)
    ctx.enqueue_copy(dst_buf=da, src_buf=ha)
    ctx.enqueue_copy(dst_buf=db, src_buf=hb)
    ctx.enqueue_function[spmm_kernel](da, db, dc, Int32(m), Int32(n),
        Int32(kk_), grid_dim=(ceildiv(kk_, 16), ceildiv(m, 16)),
        block_dim=(16, 16))
    var hc = ctx.enqueue_create_host_buffer[DType.float32](nc)
    ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
    ctx.synchronize()
    # fp64 host reference
    var worst: Float64 = 0.0
    for i in range(m):
        for j in range(kk_):
            var acc: Float64 = 0.0
            for t in range(n):
                if Float64(ha[i * n + t]) != 0.0:
                    acc += Float64(ha[i * n + t]) * Float64(hb[t * kk_ + j])
            var aabs = acc
            if aabs < 0.0:
                aabs = -aabs
            var tol = 5e-3 + 1e-5 * aabs
            var err = Float64(hc[i * kk_ + j]) - acc
            if err < 0: err = -err
            if err > tol:
                worst = 1e30
    if worst == 0.0:
        print("case ", m, "x", n, "x", kk_, " density ", density_pct, " ok")
        return True
    print("case ", m, "x", n, "x", kk_, " density ", density_pct, " FAILED")
    return False


def main() raises:
    var ctx = DeviceContext()
    if not run_case[4, 8, 6](ctx, 0x2222222, 100):
        print("FAILED")
        return
    if not run_case[64, 128, 32](ctx, 0x3333333, 30):
        print("FAILED")
        return
    if not run_case[3, 5, 4](ctx, 0x4444444, 0):
        print("FAILED")
        return
    if not run_case[5, 7, 3](ctx, 0x5555555, 40):
        print("FAILED")
        return
    print("sparse-matrix-dense-matmul mojo: all ok")
