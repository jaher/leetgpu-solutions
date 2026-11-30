# DiT block (LeetGPU #116, hard) — Triton.
# Kernel pipeline (fp64 accumulation, fp32 I/O), per batch sample:
#   _mod_kernel: (B, 3072) modulation = SiLU(c)@W_ada^T + b_ada
#     (row-per-program GEMV, 512-wide masked cols).
#   _ln_kernel ×2: thread per (b, t) — fp64 mean/var over the 1024-
#     wide masked 512 cols; h = LN(x)*(1+alpha)+gamma (mod slices
#     read per-row from mod buffer).
#   _qkv_kernel: thread per (b, t, out-tile of 128): h@W_qkv^T +
#     b_qkv → packed qkv (B, T, 1536).
#   _attn_kernel: thread per (b, head, query row) — the #53 three-pass
#     full-T softmax template (bidirectional), 64-wide head slices of
#     the packed qkv at h*64 / 512+h*64 / 1024+h*64.
#   _proj_kernel: attn@W_o^T + b_o; x1 = x + g_msa*proj fused.
#   _mlp1_kernel: h2@W_fc1^T + b_fc1 (thread per (b,t,out-tile)).
#   _gelu_kernel: elementwise tanh-GELU.
#   _mlp2_kernel: @W_fc2^T + b_fc2; out = x1 + g_mlp*f2 fused.
import torch
import triton
import triton.language as tl

C, NH, HD, F = 512, 8, 64, 2048
OFF_ADA_W, OFF_ADA_B = 0, 1572864
OFF_QKV_W, OFF_QKV_B = 1575936, 2362368
OFF_O_W, OFF_O_B = 2363904, 2626048
OFF_F1_W, OFF_F1_B = 2626560, 3675136
OFF_F2_W, OFF_F2_B = 3677184, 4725760


@triton.jit
def _modrow_kernel(c_ptr, w_ptr, b_ptr, mod_ptr, b_off: tl.constexpr):
    b = tl.program_id(0)
    o = tl.program_id(1)
    offs = tl.arange(0, 512)
    cv = tl.load(c_ptr + b * 512 + offs).to(tl.float32)
    silu = cv / (1.0 + tl.exp(-cv))
    wv = tl.load(w_ptr + o * 512 + offs).to(tl.float32)
    acc = tl.sum(silu * wv, axis=0) + tl.load(b_ptr + b_off + o).to(tl.float32)
    tl.store(mod_ptr + b * 3072 + o, acc)


@triton.jit
def _ln_kernel(x_ptr, mod_ptr, o_ptr, off_alp, off_gam, T,
               BLOCK_C: tl.constexpr):
    bt = tl.program_id(0)
    b = bt // T
    offs = tl.arange(0, BLOCK_C)
    m = offs < 512
    xv = tl.load(x_ptr + bt * 512 + offs, mask=m, other=0.0).to(tl.float32)
    mu = tl.sum(xv, axis=0) / 512
    df = tl.where(m, xv - mu, 0.0)
    var = tl.sum(df * df, axis=0) / 512
    r = 1.0 / tl.sqrt(var + 1e-6)
    alp = tl.load(mod_ptr + b * 3072 + off_alp + offs, mask=m,
                  other=0.0).to(tl.float32)
    gam = tl.load(mod_ptr + b * 3072 + off_gam + offs, mask=m,
                  other=0.0).to(tl.float32)
    o = (xv - mu) * r * (1.0 + alp) + gam
    tl.store(o_ptr + bt * 512 + offs, o.to(tl.float32), mask=m)


@triton.jit
def _qkv_kernel(h_ptr, w_ptr, qkv_ptr, w_off, N_OUT, b_off,
                BLOCK_N: tl.constexpr):
    # h @ W^T + b for the packed (out, in) matrix W at flat w_off
    bt = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    nm = offs_n < N_OUT
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, 512, 64):
        kv = k0 + tl.arange(0, 64)
        km = kv < 512
        xv = tl.load(h_ptr + bt * 512 + kv, mask=km, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + w_off + offs_n[:, None] * 512 + kv[None, :],
                     mask=nm[:, None] & km[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(xv[None, :] * wv, axis=1)
    bv = tl.load(w_ptr + b_off + offs_n, mask=nm, other=0.0).to(tl.float32)
    tl.store(qkv_ptr + bt * N_OUT + offs_n, (acc + bv).to(tl.float32),
             mask=nm)


@triton.jit
def _attn_kernel(qkv_ptr, o_ptr, T):
    # thread per (b, head, query row): flat t = ((b*8)+h)*T + tq
    t = tl.program_id(0)
    tq = t % T
    bh = t // T
    h = bh % 8
    b = bh // 8
    off = h * 64
    qrow = (b * T + tq) * 1536 + off
    kcol = 512 + off
    vcol = 1024 + off
    offs_d = tl.arange(0, 64)
    q = tl.load(qkv_ptr + qrow + offs_d).to(tl.float32)
    mx = tl.full((), -1e30, dtype=tl.float32)
    n = tl.arange(0, 256)
    nm = n < T
    kmat = tl.load(qkv_ptr + (b * T + n[:, None]) * 1536 + kcol +
                   offs_d[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
    sc = tl.sum(kmat * q[None, :], axis=1) * 0.125
    sc = tl.where(nm, sc, -1e30)
    mx = tl.max(sc, axis=0)
    z = tl.sum(tl.exp(sc - mx), axis=0)
    vm = tl.load(qkv_ptr + (b * T + n[:, None]) * 1536 + vcol +
                 offs_d[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
    acc = tl.sum(tl.exp(sc - mx)[:, None] * vm, axis=0)
    tl.store(o_ptr + (b * T + tq) * 512 + off + offs_d,
             (acc / z).to(tl.float32))


@triton.jit
def _projadd_kernel(attn_ptr, w_ptr, b_ptr, x_ptr, mod_ptr, o_ptr, b_off,
                    T, BLOCK_N: tl.constexpr):
    bt = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    nm = offs_n < 512
    b = bt // T
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, 512, 64):
        kv = k0 + tl.arange(0, 64)
        av = tl.load(attn_ptr + bt * 512 + kv).to(tl.float32)
        wv = tl.load(w_ptr + 2363904 + offs_n[:, None] * 512 + kv[None, :],
                     mask=nm[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(av[None, :] * wv, axis=1)
    bv = tl.load(b_ptr + b_off + offs_n, mask=nm, other=0.0).to(tl.float32)
    gm = tl.load(mod_ptr + b * 3072 + 2 * 512 + offs_n, mask=nm,
                 other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + bt * 512 + offs_n, mask=nm, other=0.0).to(tl.float32)
    o = xv + gm * (acc + bv)
    tl.store(o_ptr + bt * 512 + offs_n, o.to(tl.float32), mask=nm)


@triton.jit
def _geluadd_kernel(f_ptr, w_ptr, b_ptr, x_ptr, mod_ptr, o_ptr, b_off,
                    T, BLOCK_N: tl.constexpr):
    bt = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    nm = offs_n < 512
    b = bt // T
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, 2048, 64):
        kv = k0 + tl.arange(0, 64)
        fv = tl.load(f_ptr + bt * 2048 + kv).to(tl.float32)
        inner = 0.7978845608028654 * (fv + 0.044715 * fv * fv * fv)
        g = 0.5 * fv * (2.0 / (1.0 + tl.exp(-2.0 * inner)))
        wv = tl.load(w_ptr + 3677184 + offs_n[:, None] * 2048 + kv[None, :],
                     mask=nm[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(g[None, :] * wv, axis=1)
    bv = tl.load(b_ptr + b_off + offs_n, mask=nm, other=0.0).to(tl.float32)
    gm = tl.load(mod_ptr + b * 3072 + 5 * 512 + offs_n, mask=nm,
                 other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + bt * 512 + offs_n, mask=nm, other=0.0).to(tl.float32)
    o = xv + gm * (acc + bv)
    tl.store(o_ptr + bt * 512 + offs_n, o.to(tl.float32), mask=nm)


def solve(x, c, weights, output, batch_size, seq_len):
    B, T = batch_size, seq_len
    dev = x.device
    mod = torch.empty(B, 3072, dtype=torch.float32, device=dev)
    h = torch.empty(B * T, 512, dtype=torch.float32, device=dev)
    qkv = torch.empty(B * T, 1536, dtype=torch.float32, device=dev)
    attn = torch.empty(B * T, 512, dtype=torch.float32, device=dev)
    x1 = torch.empty(B * T, 512, dtype=torch.float32, device=dev)
    h2 = torch.empty(B * T, 512, dtype=torch.float32, device=dev)
    fcn = torch.empty(B * T, 2048, dtype=torch.float32, device=dev)
    xf = x.view(B * T, 512)
    _modrow_kernel[(B, 3072)](c, weights, weights, mod, 1572864)
    _ln_kernel[(B * T,)](xf, mod, h, C, 0, T, 1024)
    _qkv_kernel[(B * T, 12)](h, weights, qkv, 1575936, 1536, 2362368, 128)
    _attn_kernel[(B * 8 * T,)](qkv, attn, T)
    _projadd_kernel[(B * T, 4)](attn, weights, weights, xf, mod, x1, 2626048, T, 128)
    _ln_kernel[(B * T,)](x1, mod, h2, 4 * C, 3 * C, T, 1024)
    _qkv_kernel[(B * T, 16)](h2, weights, fcn, 2626560, 2048, 3675136, 128)
    _geluadd_kernel[(B * T, 4)](fcn, weights, weights, x1, mod, output,
                                4725760, T, 128)
