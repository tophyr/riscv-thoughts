#!/usr/bin/env python3
"""Whether a T2's essence lands on the behaviour anchor Φ, and whether the
losses that shape it agree.

  Φ's noise    the chord between Φ's points from two independent draws of
               anchor states, at 64, 256 and 1,024 states per row (draws of
               the row's own states joined along the state axis), and the
               essence's chord to Φ at each — at many states, the essence's
               own miss of Φ's point. 384 natural held-out chunks.
  per class    for each class of `novel_equivalences.py` (its two-instruction
               spelling, its equivalent, the equivalent's near-miss) and for
               natural held-out chunks: the behavioral-distance target chord
               (fixed witness states), Φ's chord (Φ averaged over 4 draws) and
               the essence's, for the equivalent pair and the near-miss; the
               essence's chord to Φ; the trained vp head's fraction of
               (chunk, anchor state) pairs with every output exact when handed
               the essence, the essence moved onto Φ's point, or moved the
               same distance in a random direction; and the cosine between the
               gradients of value prediction and of the anchor (Φ held fixed)
               on the encoder's parameters (`core.*`). A class the essence
               fails but Φ's point decodes, with a positive cosine, is one the
               encoder has not learned yet; a negative cosine, or Φ's point
               decoding worse than a random move, is the two losses
               conflicting.

Anchor states are drawn as in training (8 per row for vp, the anchor's own
256), not the held-out set.

Usage: phi_agreement.py <t2_dir> <t1_encoder.pt> [n_chunks]

`setup` and the packing and encoding helpers are imported by
`flip_and_alias.py`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

from compressor.train import (_H2DStager, _pack_step_arrays, _split_to_per_instruction,
                              _t1_predicted_wiring, _value_bits, _vp_cost, anchor_loss,
                              register_distance_targets, vp_aligned, vp_assignment, vp_loss,
                              vp_predict)
from datagen import RVT_FORMAT, Batch, draw_anchor_states
from datagen.batch import _make_valid_chunk, build_targets, pack_batch
from novel_equivalences import KINDS, sample
from scripts._common import load_frozen_encoder, load_t2, resolve_device
from tokenizer import decode_instruction

HELDOUT = 'runs/eval/t2_heldout64_len2.rvt'
FR = ('fr_in', 'fr_change', 'fr_wo', 'fr_weight')
RF = ('rf_pos', 'rf_pos_zero', 'rf_pos_one', 'rf_wo', 'rf_wo_zero', 'rf_wo_one', 'rf_wo_free', 'n_wo')
arng = np.random.default_rng(7)
t1 = t2 = dev = encoder_params = None


def setup(t2_dir, t1_path):
    global t1, t2, dev, encoder_params
    dev = resolve_device('auto')
    t1 = load_frozen_encoder(t1_path, dev)
    t2, _ = load_t2(t2_dir, t1, dev)
    encoder_params = [p for n, p in t2.named_parameters() if n.startswith('core.')]


def pack(chunks):
    rows = [_make_valid_chunk(c) for c in chunks]
    aux, ov, oiv, orv = build_targets(
        rows, lambda k: draw_anchor_states(arng, k * 8).reshape(k, 8, -1), 2, anchor_rng=arng)
    return pack_batch(rows, target_B=len(rows), target_max_tokens=18, target_max_n_instrs=2,
                      out_values=ov, in_role_values=oiv, out_regs_valid=orv, aux_payload=aux)


def staged(b):
    packed, specs, _, _ = _pack_step_arrays(b, _split_to_per_instruction(b), vp=True,
                                            valid=True, distance=False, anchor=True)
    names = ('tok pad w0 w1 wo active li lo pc in_slot out_slot out_values vp_mask in_values '
             'in_roles valid_f fr_in fr_change fr_wo fr_weight nb_change nb_wo nb_n_wo '
             'nb_target nb_valid').split()
    d = dict(zip(names, _H2DStager(dev)(packed, specs)))
    d['n_wo'] = torch.as_tensor(np.asarray(b.n_wo)).to(dev).long()
    return d


def encode(d):
    B, M = d['active'].shape
    L = d['tok'].shape[-1]
    with torch.no_grad():
        T1s, ess = t1.encode_state(d['tok'].reshape(B * M, L), d['pad'].reshape(B * M, L),
                                   d['w0'].reshape(-1), d['w1'].reshape(-1), d['wo'].reshape(-1))
        r0, r1, ro = _t1_predicted_wiring(t1, T1s)
    return t2.encode_state(ess.reshape(B, M, -1), r0.reshape(B, M), r1.reshape(B, M),
                           ro.reshape(B, M), d['active'])


def phi(fr):
    with torch.no_grad():
        return F.normalize(t2.anchor(*(fr[n] for n in FR), fr['n_wo']).float(), dim=-1)


def phi_mean(chunks, d, draws):
    """Φ averaged over `draws` independent draws of anchor states, the first
    being `d`'s."""
    p = phi(d)
    for _ in range(draws - 1):
        p = p + phi(staged(pack(chunks)))
    return F.normalize(p, dim=-1)


def targets(a, b):
    """Behavioral-distance target chord of each pair (a[i], b[i])."""
    bt = pack(a + b)
    g = lambda n: torch.as_tensor(np.asarray(getattr(bt, n))).to(dev)
    with torch.no_grad():
        D = register_distance_targets(*(g(n) for n in RF))
    i = torch.arange(len(a), device=dev)
    return torch.sqrt(2 * D[i, len(a) + i])


def row_exact(d, T, x):
    OUT_K = 2
    tb = _value_bits(d['out_values'][:, :, :OUT_K]).bool()
    valid = (d['out_slot'][:, :OUT_K] >= 0) & d['vp_mask'].bool().unsqueeze(-1)
    with torch.no_grad():
        pred = vp_predict(t2, T, x, d['in_values'], d['in_roles'], OUT_K)
        slot, _ = vp_assignment(_vp_cost(pred, d['out_values'][:, :, :OUT_K], 0.2), valid.float())
        ok = ((vp_aligned(pred, slot)[..., :32] > 0) == tb).all(-1)
    return float((ok | ~valid[:, None, :]).all(-1).float().mean())


def agreement(chunks):
    """(essence, Φ, essence-to-Φ, vp at essence / onto Φ / random, gradient
    cosine of vp and the anchor on the encoder) for one set of chunks."""
    d = staged(pack(chunks))
    p = phi_mean(chunks, d, 4)
    T, essence = encode(d)
    vp = vp_loss(t2, T, essence, d['in_values'], d['out_slot'], d['in_roles'],
                 d['out_values'], d['vp_mask'], n_out=2)
    an = anchor_loss(essence, p, d['vp_mask'])
    gv = torch.autograd.grad(vp, encoder_params, retain_graph=True, allow_unused=True)
    ga = torch.autograd.grad(an, encoder_params, allow_unused=True)
    flat = lambda g: torch.cat([(x if x is not None else torch.zeros_like(q)).reshape(-1)
                                for x, q in zip(g, encoder_params)])
    cos = float(F.cosine_similarity(flat(gv), flat(ga), dim=0))
    e = F.normalize(essence.detach().float(), dim=-1)
    T = T.detach()
    move = p - e
    r = torch.randn_like(e)
    r = F.normalize(r - (r * e).sum(-1, keepdim=True) * e, dim=-1) * move.norm(dim=-1, keepdim=True)
    vps = (row_exact(d, T, e), row_exact(d, T, F.normalize(e + move, dim=-1)),
           row_exact(d, T, F.normalize(e + r, dim=-1)))
    return e, p, float(move.norm(dim=-1).mean()), vps, cos


def heldout_chunks(n):
    with open(HELDOUT, 'rb') as f:
        b = next(iter(RVT_FORMAT.reader(f, Batch)))
    out = []
    for r in range(min(n, b.tokens.shape[0])):
        toks, at, ins = b.tokens[r].tolist(), 0, []
        for _ in range(int((b.instr_lens[r] > 0).sum())):
            i, at = decode_instruction(toks, at)
            ins.append(i)
        out.append(ins)
    return out


def main():
    setup(sys.argv[1], sys.argv[2])
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 384
    natural = heldout_chunks(N)

    print(f"Φ's noise and the essence's chord to Φ ({len(natural)} natural held-out chunks)")
    print(f'  {"states":>6s}  {"Φ, two draws":>12s}  {"essence to Φ":>12s}')
    d0 = staged(pack(natural))
    _, essence = encode(d0)
    e0 = F.normalize(essence.detach().float(), dim=-1)
    draws = [d0] + [staged(pack(natural)) for _ in range(31)]
    for k in (1, 4, 16):
        join = lambda ds: dict({n: torch.cat([x[n] for x in ds], -1) for n in FR}, n_wo=ds[0]['n_wo'])
        a, b = phi(join(draws[:k])), phi(join(draws[16:16 + k]))
        print(f'  {64 * k:6d}  {float((a - b).norm(dim=-1).mean()):12.4f}  '
              f'{float((e0 - a).norm(dim=-1).mean()):12.4f}')

    print(f'\nper class ({N} chunks each; equivalent / near-miss chords; vp row-exact at the '
          f'essence / moved onto Φ / moved at random; vp·anchor gradient cosine on the encoder)')
    print(f'  {"class":13s} {"target":>13s} {"Φ":>13s} {"essence":>13s} {"ess→Φ":>6s}  '
          f'{"vp":>17s}  {"cos":>6s}')
    for kind in KINDS:
        trip = [sample(kind) for _ in range(N)]
        X, Y, Z = ([t[k] for t in trip] for k in range(3))
        ex, px, track, vps, cos = agreement(X)
        ey, py = encode(staged(pack(Y)))[1], phi_mean(Y, staged(pack(Y)), 4)
        ez, pz = encode(staged(pack(Z)))[1], phi_mean(Z, staged(pack(Z)), 4)
        ey, ez = F.normalize(ey.detach().float(), dim=-1), F.normalize(ez.detach().float(), dim=-1)
        te, tn = targets(X, Y), targets(Y, Z)
        ch = lambda a, b: float((a - b).norm(dim=-1).mean())
        print(f'  {kind:13s} {te.mean():5.3f} / {tn.mean():5.3f} {ch(px, py):5.3f} / {ch(py, pz):5.3f} '
              f'{ch(ex, ey):5.3f} / {ch(ey, ez):5.3f} {track:6.3f}  '
              f'{vps[0]:.3f}/{vps[1]:.3f}/{vps[2]:.3f}  {cos:+6.3f}')
    _, _, track, vps, cos = agreement(natural)
    print(f'  {"natural":13s} {"":13s} {"":13s} {"":13s} {track:6.3f}  '
          f'{vps[0]:.3f}/{vps[1]:.3f}/{vps[2]:.3f}  {cos:+6.3f}')


if __name__ == '__main__':
    main()
