"""The behaviour anchor's relational layer as fused Triton kernels.

For every (row, state) the layer sums, over the row's outputs o (masked by
`real`), its own-bit encoding plus a slot embedding plus Σ over inputs p of
relu(rel(features(o, p)) + slot embedding + input embedding), where features
are the bits of o XOR x_p, the bits of o − x_p, and the agreement of o's bits
with x_p's shifted by each offset in −24..24 (`relational_features`,
`compressor/model.py`). Written in plain PyTorch this materializes every
(row, state, output, input) pair's features and pre-activations — several
GB per step, moved through memory in the forward and again in the backward.
Here each tile of states builds its features in registers, multiplies them by
the weights on the tensor cores, and writes only the per-(row, state) sum and
one bit per channel saying where each pair's ReLU passed; the backward
rebuilds the features, reads those bits instead of recomputing the
projection, and accumulates the weight gradients in registers across tiles,
adding them to memory once per program. Outside FP32 ('highest') mode the
multiplies take FP16 operands, which round as TF32 does (the backward scales
each tile's gradients by a power of two first).

`phi_rel` is a torch.library op with its own autograd, so it compiles into
the captured training step. It computes the same function as the PyTorch
form up to the order of floating-point sums
(`compressor/tests/test_phi_kernel.py`).
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

N_BITS = 32
OFF_LO, OFF_HI = -24, 24            # _OFFSETS in compressor/model.py
N_FEATURES = 2 * N_BITS + (OFF_HI - OFF_LO + 1)   # 113: XOR, difference, agreement


@triton.jit
def _feature_chunk(xv, ov, CHUNK: tl.constexpr, j):
    """Features of one 32-column chunk for pairs (xv, ov) (M, 1) uint32 at
    chunk columns j (1, 32): 0 the bits of o XOR x, 1 the bits of o − x, 2
    and 3 the agreement at offsets −24..7 and 8..24 (columns past 24 are 0),
    each bit as ±1 and each agreement 1 − 2·popcount/(32 − |k|)."""
    if CHUNK == 0:
        f = (((ov ^ xv) >> j.to(tl.uint32)) & 1).to(tl.float32) * 2.0 - 1.0
    elif CHUNK == 1:
        f = (((ov - xv) >> j.to(tl.uint32)) & 1).to(tl.float32) * 2.0 - 1.0
    else:
        base = -24 if CHUNK == 2 else 8
        k = j + base                                                        # (1, 32) int32
        kp = tl.maximum(k, 0).to(tl.uint32)
        kn = tl.maximum(-k, 0).to(tl.uint32)
        xs = tl.where(k >= 0, xv << kp, xv >> kn)
        full = 0xFFFFFFFF
        keep_pos = full ^ ((tl.full(kp.shape, 1, tl.uint32) << kp) - 1)
        keep_neg = tl.where(kn > 0, (tl.full(kn.shape, 1, tl.uint32) << (32 - kn)) - 1,
                            tl.full(kn.shape, full, tl.uint32))
        keep = tl.where(k >= 0, keep_pos, keep_neg)
        pc = libdevice.popc(((ov ^ xs) & keep).to(tl.int32)).to(tl.float32)
        absk = tl.abs(k).to(tl.float32)
        f = tl.where(k <= 24, 1.0 - 2.0 * pc / (32.0 - absk), 0.0)
    return f


@triton.jit
def _w_chunk(w_ptr, CHUNK: tl.constexpr, c, j, NF: tl.constexpr):
    """Weight columns of one chunk, transposed: (32, HD) from W (HD, NF)."""
    col = CHUNK * 32 + j                                                    # (32, 1)
    return tl.load(w_ptr + c * NF + col, mask=col < NF, other=0.0)


@triton.jit
def _tile_index(n0, M: tl.constexpr, O_PAD: tl.constexpr, P_PAD: tl.constexpr):
    """(state, output, input) of each of a tile's M pairs, input-major: the
    pairs of one input form a contiguous block of (state, output) rows, so
    the sum over inputs adds whole blocks."""
    SO: tl.constexpr = M // P_PAD
    m = tl.arange(0, M)
    so = m % SO
    return n0 + so // O_PAD, so % O_PAD, m // SO


@triton.jit
def _features(x_ptr, o_ptr, n, oi, pi, N, P, O):
    """Features of the tile's pairs as four (M, 32) chunks, and which pairs
    are real."""
    valid = (n < N) & (oi < O) & (pi < P)
    xv = tl.load(x_ptr + n * P + pi, mask=valid, other=0).to(tl.uint32)[:, None]
    ov = tl.load(o_ptr + n * O + oi, mask=valid, other=0).to(tl.uint32)[:, None]
    j = tl.arange(0, 32)[None, :]
    return (_feature_chunk(xv, ov, 0, j), _feature_chunk(xv, ov, 1, j),
            _feature_chunk(xv, ov, 2, j), _feature_chunk(xv, ov, 3, j), valid)


@triton.jit
def _project(f, w, acc, IEEE: tl.constexpr):
    """acc + f @ w. Outside IEEE mode the operands go in as FP16: the same
    10-bit mantissa TF32 rounds them to, at twice the tensor-core rate, for
    features in [-1, 1] and weights far from FP16's range limits."""
    if IEEE:
        return tl.dot(f, w, acc, input_precision="ieee")
    return tl.dot(f.to(tl.float16), w.to(tl.float16), acc, out_dtype=tl.float32)


@triton.jit
def _relational(x_ptr, o_ptr, wr_ptr, n, oi, pi, N, P, O, NF: tl.constexpr, HD: tl.constexpr,
                M: tl.constexpr, IEEE: tl.constexpr):
    """The projection (M, HD) of the tile's pairs' features."""
    jw = tl.arange(0, 32)[:, None]
    c = tl.arange(0, HD)[None, :]
    f0, f1, f2, f3, valid = _features(x_ptr, o_ptr, n, oi, pi, N, P, O)
    acc = tl.zeros((M, HD), tl.float32)
    acc = _project(f0, _w_chunk(wr_ptr, 0, c, jw, NF), acc, IEEE)
    acc = _project(f1, _w_chunk(wr_ptr, 1, c, jw, NF), acc, IEEE)
    acc = _project(f2, _w_chunk(wr_ptr, 2, c, jw, NF), acc, IEEE)
    acc = _project(f3, _w_chunk(wr_ptr, 3, c, jw, NF), acc, IEEE)
    return acc, valid


@triton.jit
def _own_bits(o_ptr, n0, N, O, SO: tl.constexpr, O_PAD: tl.constexpr):
    so = tl.arange(0, SO)
    n = n0 + so // O_PAD
    oi = so % O_PAD
    ok = (n < N) & (oi < O)
    ov = tl.load(o_ptr + n * O + oi, mask=ok, other=0).to(tl.uint32)[:, None]
    j = tl.arange(0, 32)[None, :].to(tl.uint32)
    return ((ov >> j) & 1).to(tl.float32) * 2.0 - 1.0, n, oi, ok


@triton.jit
def _phi_fwd_kernel(x_ptr, o_ptr, real_ptr, wr_ptr, wown_ptr, emb_ptr, inemb_ptr, h_ptr, mask_ptr,
                    N, W, P, O, n_tiles,
                    NF: tl.constexpr, HD: tl.constexpr, O_PAD: tl.constexpr, P_PAD: tl.constexpr,
                    BLOCK_S: tl.constexpr, IEEE: tl.constexpr):
    M: tl.constexpr = BLOCK_S * O_PAD * P_PAD
    SO: tl.constexpr = BLOCK_S * O_PAD
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    c = tl.arange(0, HD)[None, :]
    jw = tl.arange(0, 32)[:, None]
    wown_t = tl.load(wown_ptr + c * 32 + jw)                                 # (32, HD)
    # The embeddings a tile adds depend only on each pair's (output, input),
    # the same in every tile: loaded once per program.
    _, oi0, pi0 = _tile_index(0, M, O_PAD, P_PAD)
    emb_m = (tl.load(emb_ptr + oi0[:, None] * HD + c, mask=(oi0 < O)[:, None], other=0.0)
             + tl.load(inemb_ptr + pi0[:, None] * HD + c, mask=(pi0 < P)[:, None], other=0.0))
    o_so0 = tl.arange(0, SO) % O_PAD
    emb_so = tl.load(emb_ptr + o_so0[:, None] * HD + c, mask=(o_so0 < O)[:, None], other=0.0)
    for tile in range(tl.program_id(0), n_tiles, tl.num_programs(0)):
        n0 = tile * BLOCK_S
        n, oi, pi = _tile_index(n0, M, O_PAD, P_PAD)
        acc, valid = _relational(x_ptr, o_ptr, wr_ptr, n, oi, pi, N, P, O, NF, HD, M, IEEE)
        pre = acc + emb_m
        on = valid[:, None] & (pre > 0.0)
        rl = tl.where(on, pre, 0.0)
        # Which channels each pair's ReLU passes, one bit per channel: the
        # backward reads this instead of recomputing the projection.
        bit = tl.full((1, HD), 1, tl.int64) << c.to(tl.int64)
        tl.store(mask_ptr + (n * P_PAD + pi) * O_PAD + oi,
                 tl.sum(tl.where(on, bit, 0), axis=1), mask=n < N)
        rsum = tl.sum(tl.reshape(rl, (P_PAD, SO, HD)), axis=0)               # (SO, HD)
        s_bits, n_so, o_so, ok = _own_bits(o_ptr, n0, N, O, SO, O_PAD)
        own = tl.dot(s_bits, wown_t, input_precision=prec)
        real = tl.load(real_ptr + (n_so // W) * O + o_so, mask=ok, other=0.0)
        hv = (own + emb_so + rsum) * real[:, None]
        hs = tl.sum(tl.reshape(hv, (BLOCK_S, O_PAD, HD)), axis=1)            # (BLOCK_S, HD)
        ns = n0 + tl.arange(0, BLOCK_S)
        tl.store(h_ptr + ns[:, None] * HD + c, hs, mask=(ns < N)[:, None])


@triton.jit
def _phi_bwd_kernel(dh_ptr, x_ptr, o_ptr, real_ptr, mask_ptr, dwr_ptr, demb_ptr, din_ptr,
                    N, W, P, O, n_tiles,
                    NF: tl.constexpr, HD: tl.constexpr, O_PAD: tl.constexpr, P_PAD: tl.constexpr,
                    BLOCK_S: tl.constexpr, IEEE: tl.constexpr):
    M: tl.constexpr = BLOCK_S * O_PAD * P_PAD
    SO: tl.constexpr = BLOCK_S * O_PAD
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    c = tl.arange(0, HD)[None, :]
    g0 = tl.zeros((HD, 32), tl.float32)
    g1 = tl.zeros((HD, 32), tl.float32)
    g2 = tl.zeros((HD, 32), tl.float32)
    g3 = tl.zeros((HD, 32), tl.float32)
    gemb = tl.zeros((O_PAD, HD), tl.float32)
    gin = tl.zeros((P_PAD, HD), tl.float32)
    for tile in range(tl.program_id(0), n_tiles, tl.num_programs(0)):
        n0 = tile * BLOCK_S
        n, oi, pi = _tile_index(n0, M, O_PAD, P_PAD)
        f0, f1, f2, f3, valid = _features(x_ptr, o_ptr, n, oi, pi, N, P, O)
        bits = tl.load(mask_ptr + (n * P_PAD + pi) * O_PAD + oi, mask=n < N, other=0)
        on = ((bits[:, None] >> c.to(tl.int64)) & 1) != 0
        s_bits, n_so, o_so, ok = _own_bits(o_ptr, n0, N, O, SO, O_PAD)
        real_so = tl.load(real_ptr + (n_so // W) * O + o_so, mask=ok, other=0.0)
        g_so = tl.load(dh_ptr + n_so[:, None] * HD + c, mask=ok[:, None], other=0.0) * real_so[:, None]
        # A pair's incoming gradient is its (state, output)'s, the same for
        # every input: broadcast over the input-major blocks, not reloaded.
        g_m = tl.reshape(tl.broadcast_to(g_so[None, :, :], (P_PAD, SO, HD)), (M, HD))
        gp = tl.where(valid[:, None] & on, g_m, 0.0)                               # (M, HD)
        if IEEE:
            gpt = tl.trans(gp)
            g0 = tl.dot(gpt, f0, g0, input_precision="ieee")
            g1 = tl.dot(gpt, f1, g1, input_precision="ieee")
            g2 = tl.dot(gpt, f2, g2, input_precision="ieee")
            g3 = tl.dot(gpt, f3, g3, input_precision="ieee")
        else:
            # FP16 operands with the tile's gradients scaled by a power of two
            # to near 1, so none underflow FP16's range: the scaling is exact,
            # and the operands keep the 10-bit mantissa TF32 gives them.
            top = tl.max(tl.abs(gp))
            scale = tl.where(top > 0, tl.exp2(tl.ceil(tl.log2(tl.maximum(top, 1e-30)))), 1.0)
            gpt = tl.trans((gp / scale).to(tl.float16))
            g0 += tl.dot(gpt, f0.to(tl.float16), out_dtype=tl.float32) * scale
            g1 += tl.dot(gpt, f1.to(tl.float16), out_dtype=tl.float32) * scale
            g2 += tl.dot(gpt, f2.to(tl.float16), out_dtype=tl.float32) * scale
            g3 += tl.dot(gpt, f3.to(tl.float16), out_dtype=tl.float32) * scale
        gemb += tl.sum(tl.reshape(g_so, (BLOCK_S, O_PAD, HD)), axis=0)
        gp3 = tl.reshape(gp, (P_PAD, SO, HD))
        gemb += tl.sum(tl.reshape(tl.sum(gp3, axis=0), (BLOCK_S, O_PAD, HD)), axis=0)
        gin += tl.sum(gp3, axis=1)
    cc = tl.arange(0, HD)[:, None]
    j = tl.arange(0, 32)[None, :]
    tl.atomic_add(dwr_ptr + cc * NF + j, g0)
    tl.atomic_add(dwr_ptr + cc * NF + 32 + j, g1)
    tl.atomic_add(dwr_ptr + cc * NF + 64 + j, g2)
    tl.atomic_add(dwr_ptr + cc * NF + 96 + j, g3, mask=(96 + j) < NF)
    oo = tl.arange(0, O_PAD)[:, None]
    tl.atomic_add(demb_ptr + oo * HD + c, gemb, mask=oo < O)
    pp = tl.arange(0, P_PAD)[:, None]
    tl.atomic_add(din_ptr + pp * HD + c, gin, mask=pp < P)


# (state, output, input) pairs per tile, forward and backward: shared memory
# bounds each.
@triton.jit
def _phi_own_bwd_kernel(dh_ptr, o_ptr, real_ptr, dwown_ptr, N, W, O, n_tiles,
                        HD: tl.constexpr, O_PAD: tl.constexpr, BLOCK_S: tl.constexpr, IEEE: tl.constexpr):
    """The own-bit weights' gradient: Σ over (row, state, output) of the
    output's real mask times the incoming gradient, outer the output's bits."""
    SO: tl.constexpr = BLOCK_S * O_PAD
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    c = tl.arange(0, HD)[None, :]
    gown = tl.zeros((HD, 32), tl.float32)
    for tile in range(tl.program_id(0), n_tiles, tl.num_programs(0)):
        n0 = tile * BLOCK_S
        s_bits, n_so, o_so, ok = _own_bits(o_ptr, n0, N, O, SO, O_PAD)
        real_so = tl.load(real_ptr + (n_so // W) * O + o_so, mask=ok, other=0.0)
        g_so = tl.load(dh_ptr + n_so[:, None] * HD + c, mask=ok[:, None], other=0.0) * real_so[:, None]
        gown = tl.dot(tl.trans(g_so), s_bits, gown, input_precision=prec)
    tl.atomic_add(dwown_ptr + tl.arange(0, HD)[:, None] * 32 + tl.arange(0, 32)[None, :], gown)


_TILE_PAIRS = 128
_TILE_PAIRS_BWD = 32


def _launch_shape(N, O, P, tile_pairs=None):
    O_PAD, P_PAD = triton.next_power_of_2(O), triton.next_power_of_2(P)
    block_s = max(1, (tile_pairs or _TILE_PAIRS) // (O_PAD * P_PAD))
    n_tiles = triton.cdiv(N, block_s)
    return O_PAD, P_PAD, block_s, n_tiles


_N_PROGRAMS = 4 * 128      # a few programs per SM; each strides over tiles


def _ieee():
    return torch.get_float32_matmul_precision() == 'highest'


@torch.library.triton_op('riscv::phi_rel_fwd', mutates_args={})
def _phi_rel_fwd(x: torch.Tensor, o: torch.Tensor, real: torch.Tensor, wr: torch.Tensor,
                 wown: torch.Tensor, emb: torch.Tensor,
                 inemb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    R, W, P = x.shape
    O, HD = o.shape[2], wr.shape[0]
    N = R * W
    O_PAD, P_PAD, block_s, n_tiles = _launch_shape(N, O, P)
    h = torch.empty((R, W, HD), device=x.device, dtype=torch.float32)
    # One bit per channel per pair, by (state, input, output).
    mask = torch.empty((N * O_PAD * P_PAD,), device=x.device, dtype=torch.int64)
    grid = (min(n_tiles, _N_PROGRAMS),)
    torch.library.wrap_triton(_phi_fwd_kernel)[grid](
        x, o, real, wr, wown, emb, inemb, h, mask, N, W, P, O, n_tiles,
        NF=N_FEATURES, HD=HD, O_PAD=O_PAD, P_PAD=P_PAD, BLOCK_S=block_s, IEEE=_ieee(),
        num_warps=4, num_stages=1)
    return h, mask


@torch.library.triton_op('riscv::phi_rel_bwd', mutates_args={})
def _phi_rel_bwd(dh: torch.Tensor, x: torch.Tensor, o: torch.Tensor, real: torch.Tensor,
                 wr: torch.Tensor, wown: torch.Tensor, emb: torch.Tensor, inemb: torch.Tensor,
                 mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, W, P = x.shape
    O, HD = o.shape[2], wr.shape[0]
    N = R * W
    O_PAD, P_PAD, block_s, n_tiles = _launch_shape(N, O, P, _TILE_PAIRS_BWD)
    dwr, dwown = torch.zeros_like(wr), torch.zeros_like(wown)
    demb, din = torch.zeros_like(emb), torch.zeros_like(inemb)
    dh = dh.contiguous()
    torch.library.wrap_triton(_phi_bwd_kernel)[(min(n_tiles, _N_PROGRAMS),)](
        dh, x, o, real, mask, dwr, demb, din, N, W, P, O, n_tiles,
        NF=N_FEATURES, HD=HD, O_PAD=O_PAD, P_PAD=P_PAD, BLOCK_S=block_s, IEEE=_ieee(),
        num_warps=4, num_stages=1)
    so_s = max(1, 64 // O_PAD)
    so_tiles = triton.cdiv(N, so_s)
    torch.library.wrap_triton(_phi_own_bwd_kernel)[(min(so_tiles, _N_PROGRAMS),)](
        dh, o, real, dwown, N, W, O, so_tiles, HD=HD, O_PAD=O_PAD, BLOCK_S=so_s, IEEE=_ieee(),
        num_warps=4, num_stages=1)
    return dwr, dwown, demb, din


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output[1])


def _backward(ctx, dh, _dmask):
    x, o, real, wr, wown, emb, inemb, mask = ctx.saved_tensors
    dwr, dwown, demb, din = _phi_rel_bwd(dh, x, o, real, wr, wown, emb, inemb, mask)
    return None, None, None, dwr, dwown, demb, din


_phi_rel_fwd.register_autograd(_backward, setup_context=_setup_context)


def phi_rel(x, o, real, wr, wown, emb, inemb):
    """x (R, W, P) and o (R, W, O) int32 32-bit values, real (R, O) float,
    wr (HD, 113), wown (HD, 32), emb (O, HD), inemb (P, HD) -> (R, W, HD)."""
    return _phi_rel_fwd(x, o, real, wr, wown, emb, inemb)[0]


# ---------------------------------------------------------------------------
# The state MLP and the weighted mean over states, fused.
#
# For each row r: Σ_w w[r, w] · relu(Ws · relu(h[r, w] + bias) + bs). Written in
# PyTorch it writes and rereads (rows × states × channels) intermediates in
# both directions; here each row's states are read once and the MLP is applied
# in registers. The backward recomputes the MLP from h.
# ---------------------------------------------------------------------------

@triton.jit
def _pool_fwd_kernel(h_ptr, w_ptr, bias_ptr, ws_ptr, bs_ptr, out_ptr, R, W,
                     HD: tl.constexpr, BW: tl.constexpr, IEEE: tl.constexpr):
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    c = tl.arange(0, HD)[None, :]
    ws_t = tl.load(ws_ptr + c * HD + tl.arange(0, HD)[:, None])               # (HD_in, HD_out)
    bias = tl.load(bias_ptr + c)
    bs = tl.load(bs_ptr + c)
    for r in range(tl.program_id(0), R, tl.num_programs(0)):
        acc = tl.zeros((HD,), tl.float32)
        for w0 in range(0, W, BW):
            ww = w0 + tl.arange(0, BW)
            ok = ww < W
            h = tl.load(h_ptr + (r * W + ww)[:, None] * HD + c, mask=ok[:, None], other=0.0)
            z = tl.maximum(h + bias, 0.0)
            y = tl.maximum(tl.dot(z, ws_t, input_precision=prec) + bs, 0.0)
            wt = tl.load(w_ptr + r * W + ww, mask=ok, other=0.0)
            acc += tl.sum(y * wt[:, None], axis=0)
        tl.store(out_ptr + r * HD + tl.arange(0, HD), acc)


@triton.jit
def _pool_bwd_kernel(dout_ptr, h_ptr, w_ptr, bias_ptr, ws_ptr, bs_ptr,
                     dh_ptr, dbias_ptr, dws_ptr, dbs_ptr, R, W,
                     HD: tl.constexpr, BW: tl.constexpr, IEEE: tl.constexpr):
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    c = tl.arange(0, HD)[None, :]
    k = tl.arange(0, HD)[:, None]
    ws_t = tl.load(ws_ptr + c * HD + k)                                         # (HD_in, HD_out)
    ws = tl.load(ws_ptr + k * HD + c)                                           # (HD_out, HD_in)
    bias = tl.load(bias_ptr + c)
    bs = tl.load(bs_ptr + c)
    gws = tl.zeros((HD, HD), tl.float32)
    gbs = tl.zeros((HD,), tl.float32)
    gbias = tl.zeros((HD,), tl.float32)
    for r in range(tl.program_id(0), R, tl.num_programs(0)):
        dout = tl.load(dout_ptr + r * HD + c)                                    # (1, HD)
        for w0 in range(0, W, BW):
            ww = w0 + tl.arange(0, BW)
            ok = ww < W
            h = tl.load(h_ptr + (r * W + ww)[:, None] * HD + c, mask=ok[:, None], other=0.0)
            zpre = h + bias
            z = tl.maximum(zpre, 0.0)
            ypre = tl.dot(z, ws_t, input_precision=prec) + bs
            wt = tl.load(w_ptr + r * W + ww, mask=ok, other=0.0)
            dpre = tl.where(ypre > 0.0, dout * wt[:, None], 0.0)                 # (BW, HD_out)
            dz = tl.dot(dpre, ws, input_precision=prec)                          # (BW, HD_in)
            dh = tl.where(zpre > 0.0, dz, 0.0)
            tl.store(dh_ptr + (r * W + ww)[:, None] * HD + c, dh, mask=ok[:, None])
            gws = tl.dot(tl.trans(dpre), z, gws, input_precision=prec)          # (HD_out, HD_in)
            gbs += tl.sum(dpre, axis=0)
            gbias += tl.sum(dh, axis=0)
    tl.atomic_add(dws_ptr + k * HD + c, gws)
    tl.atomic_add(dbs_ptr + tl.arange(0, HD), gbs)
    tl.atomic_add(dbias_ptr + tl.arange(0, HD), gbias)


_POOL_BW = 64


@torch.library.triton_op('riscv::phi_pool_fwd', mutates_args={})
def _phi_pool_fwd(h: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, ws: torch.Tensor,
                  bs: torch.Tensor) -> torch.Tensor:
    R, W, HD = h.shape
    out = torch.empty((R, HD), device=h.device, dtype=torch.float32)
    torch.library.wrap_triton(_pool_fwd_kernel)[(min(R, _N_PROGRAMS),)](
        h, w, bias, ws, bs, out, R, W, HD=HD, BW=_POOL_BW, IEEE=_ieee(), num_warps=4, num_stages=1)
    return out


@torch.library.triton_op('riscv::phi_pool_bwd', mutates_args={})
def _phi_pool_bwd(dout: torch.Tensor, h: torch.Tensor, w: torch.Tensor, bias: torch.Tensor,
                  ws: torch.Tensor, bs: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, W, HD = h.shape
    dh = torch.empty_like(h)
    dbias, dws, dbs = torch.zeros_like(bias), torch.zeros_like(ws), torch.zeros_like(bs)
    torch.library.wrap_triton(_pool_bwd_kernel)[(min(R, _N_PROGRAMS),)](
        dout.contiguous(), h, w, bias, ws, bs, dh, dbias, dws, dbs, R, W,
        HD=HD, BW=_POOL_BW, IEEE=_ieee(), num_warps=4, num_stages=1)
    return dh, dbias, dws, dbs


def _pool_setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _pool_backward(ctx, dout):
    h, w, bias, ws, bs = ctx.saved_tensors
    dh, dbias, dws, dbs = _phi_pool_bwd(dout, h, w, bias, ws, bs)
    return dh, None, dbias, dws, dbs


_phi_pool_fwd.register_autograd(_pool_backward, setup_context=_pool_setup_context)


def phi_pool(h, w, bias, ws, bs):
    """h (R, W, HD) per-(row, state) encodings, w (R, W) the states'
    normalized weights -> (R, HD): Σ_w w · relu(ws · relu(h + bias) + bs)."""
    return _phi_pool_fwd(h.contiguous(), w.contiguous(), bias, ws, bs)
