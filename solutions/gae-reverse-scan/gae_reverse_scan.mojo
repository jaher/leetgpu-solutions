# GAE Reverse Scan (LeetGPU #110) — Modular Mojo GPU kernel on the
# GB10. One THREAD per batch row: scalar reverse carry loop
# carry = delta[t] + c*carry from t = S-1 down to 0 (zero initial
# carry), delta[t] = r[t] + gamma*V[t+1] - V[t] with zero bootstrap at
# t = S-1 (GAMMA on the next-value term, c = gamma*lam on the carry).
# Rows independent — no atomics. fp64 accumulation. Mojo 1.2.0,
# max.gpu.
from std.math import sqrt
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def gae_kernel(r: Pointer[Float32, MutAnyOrigin],
               v: Pointer[Float32, MutAnyOrigin],
               a: Pointer[Float32, MutAnyOrigin],
               S: Int32, gamma: Float64, c: Float64):
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var carry: Float64 = 0.0
    var t = Int(S) - 1
    while t >= 0:
        var nv: Float64 = 0.0
        if t + 1 < Int(S):
            nv = Float64(v.unsafe_offset(b * Int(S) + t + 1)[])
        var delta = Float64(r.unsafe_offset(b * Int(S) + t)[]) + gamma * nv \
            - Float64(v.unsafe_offset(b * Int(S) + t)[])
        carry = delta + c * carry
        a.unsafe_offset(b * Int(S) + t)[] = Float32(carry)
        t -= 1


def run_case[B: Int, S: Int](ctx: DeviceContext, seed: UInt64,
        gamma: Float64, lam: Float64, mode: Int) raises -> Bool:
    # mode 0: statement example; 1: LCG random
    comptime n = B * S
    var hr = ctx.enqueue_create_host_buffer[DType.float32](n)
    var hv = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ha = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    if mode == 0:
        # rewards [1,2,3,4], values [0.5,1,1.5,2]
        hr[0] = 1.0
        hr[1] = 2.0
        hr[2] = 3.0
        hr[3] = 4.0
        hv[0] = 0.5
        hv[1] = 1.0
        hv[2] = 1.5
        hv[3] = 2.0
    else:
        var rng_state: UInt64 = seed
        for i in range(n):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hr[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hv[i] = Float32((rng_state >> 33) % 2000) / 1000.0 - 1.0
    # fp64 host reference
    var href = ctx.enqueue_create_host_buffer[DType.float64](n)
    ctx.synchronize()
    var c = gamma * lam
    for b in range(B):
        var carry: Float64 = 0.0
        var t = S - 1
        while t >= 0:
            var nv: Float64 = 0.0
            if t + 1 < S:
                nv = Float64(hv[b * S + t + 1])
            var delta = Float64(hr[b * S + t]) + gamma * nv - Float64(
                hv[b * S + t])
            carry = delta + c * carry
            href[b * S + t] = carry
            t -= 1
    var dr = ctx.enqueue_create_buffer[DType.float32](n)
    var dv = ctx.enqueue_create_buffer[DType.float32](n)
    var da = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=dr, src_buf=hr)
    ctx.enqueue_copy(dst_buf=dv, src_buf=hv)
    ctx.synchronize()
    ctx.enqueue_function[gae_kernel](dr, dv, da, Int32(S), gamma, c,
        grid_dim=B, block_dim=1)
    ctx.enqueue_copy(dst_buf=ha, src_buf=da)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        var got = Float64(ha[i])
        var want = href[i]
        var diff = got - want
        if diff < 0:
            diff = -diff
        var awant = want if want > 0 else -want
        if diff > 1e-5 + 1e-5 * awant:
            bad += 1
            if bad <= 3:
                print("  [", i, "] got ", got, " want ", want)
    print("case B=", B, " S=", S, " gamma=", gamma, " lam=", lam,
          " ok (bad ", bad, ")")
    return bad == 0


def main() raises:
    var ctx = DeviceContext()
    if not run_case[1, 1](ctx, 0x1111111, 0.99, 0.95, 1):
        print("FAILED")
        return
    if not run_case[1, 4](ctx, 0, 0.9, 0.5, 0):
        print("FAILED")
        return
    if not run_case[2, 4](ctx, 0x2222222, 0.0, 0.95, 1):
        print("FAILED")
        return
    if not run_case[4, 100](ctx, 0x3333333, 0.9, 0.8, 1):
        print("FAILED")
        return
    if not run_case[2, 257](ctx, 0x4444444, 0.99, 0.95, 1):
        print("FAILED")
        return
    if not run_case[16, 1024](ctx, 0x5555555, 0.99, 0.95, 1):
        print("FAILED")
        return
    print("gae-reverse-scan mojo: all ok")
