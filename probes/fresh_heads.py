#!/usr/bin/env python3
"""Whether Φ's point is as decodable as the essence: two fresh vp heads of the
trained head's shape, on a frozen T2 (encoder and Φ), trained side by side on
the same fresh batches of its training corpus — one reading the essence, one
reading Φ averaged over K draws of anchor states — and scored on held-out
chunks every 5,000 steps (exact match over (chunk, state, output) triples).
A Φ head far below the essence head means value prediction cannot be met at
Φ's point, and the anchor pulls the essence away from a decodable code. K > 1
separates Φ's sampling noise from what its expected point carries. Trains its
own heads; takes about an hour per 40k steps at K = 1.

Usage: fresh_heads.py <t2_dir> <t1_encoder.pt> <config.json> [steps] [K]
"""
import multiprocessing as mp
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

T2_DIR, T1_PATH, CONFIG = sys.argv[1], sys.argv[2], sys.argv[3]
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 40000
K = int(sys.argv[5]) if len(sys.argv) > 5 else 1
FR = ('fr_in', 'fr_change', 'fr_wo', 'fr_weight', 'n_wo')
HELDOUT = 'runs/eval/t2_heldout64_len2.rvt'


def chunks_of(batch):
    from datagen.batch import _make_valid_chunk
    from tokenizer import decode_instruction
    out = []
    for b in range(batch.tokens.shape[0]):
        toks, at, ins = batch.tokens[b].tolist(), 0, []
        for _ in range(int((batch.instr_lens[b] > 0).sum())):
            i, at = decode_instruction(toks, at)
            ins.append(i)
        out.append(_make_valid_chunk(ins))
    return out


def extra_draws(chunks, rng, max_len):
    """K-1 more records of Φ's fields for the same chunks at fresh states."""
    from datagen import draw_anchor_states
    from datagen.batch import build_targets, pack_batch
    out = []
    for _ in range(K - 1):
        aux, ov, oiv, orv = build_targets(
            chunks, lambda k: draw_anchor_states(rng, k * 8).reshape(k, 8, -1), max_len, anchor_rng=rng)
        pb = pack_batch(chunks, target_B=len(chunks), target_max_tokens=9 * max_len,
                        target_max_n_instrs=max_len, out_values=ov, in_role_values=oiv,
                        out_regs_valid=orv, aux_payload=aux)
        out.append({n: getattr(pb, n) for n in FR})
    return out


def worker(seed, q):
    from datagen.__main__ import _build_batches_iter
    cfg = types.SimpleNamespace(rule='cap=2', heldout_anchors=False, n_states=8, config=CONFIG,
                                batch_size=128, max_invalid_window=32)
    rng = np.random.default_rng([seed, 99])
    for b in _build_batches_iter(cfg, seed):
        q.put((b, extra_draws(chunks_of(b), rng, 2)))


def main():
    from compressor.model import VPHead
    from compressor.train import (_split_to_per_instruction, _t2_assemble, _value_bits, _vp_cost,
                                  vp_aligned, vp_assignment, vp_loss, vp_predict)
    from datagen import RVT_FORMAT, Batch, AUX_CE_IGNORE
    from scripts._common import load_frozen_encoder, load_t2
    dev = 'cuda'
    t1 = load_frozen_encoder(T1_PATH, dev)
    t2, hp = load_t2(T2_DIR, t1, dev)
    for p in t2.parameters():
        p.requires_grad_(False)
    torch.manual_seed(0)
    lins = [m for m in t2.vp_head.modules() if isinstance(m, torch.nn.Linear)]
    heads = {k: VPHead(lins[0].in_features, lins[-1].out_features, hp['vp_head_depth']).to(dev)
             for k in ('essence', 'phi')}
    opts = {k: torch.optim.Adam(h.parameters(), lr=3e-4) for k, h in heads.items()}
    wrap = lambda h: types.SimpleNamespace(vp_head=h, d_colour=t2.d_colour, d_out=t2.d_out,
                                           d_event=t2.d_event, max_input_slots=t2.max_input_slots)

    def phi(fr):
        g = lambda n: torch.as_tensor(np.asarray(fr[n])).to(dev)
        return F.normalize(t2.anchor(*(g(n) for n in FR[:4]), g('n_wo').long()).float(), dim=-1)

    def tensors(batch, extra):
        n_chunks, max_ni = batch.instr_lens.shape
        with torch.no_grad():
            T, e = t2.encode_state(*_t2_assemble(t1, _split_to_per_instruction(batch), n_chunks, max_ni, dev))
            p = phi({n: getattr(batch, n) for n in FR})
            for fr in extra:
                p = p + phi(fr)
        g = lambda n: torch.as_tensor(np.asarray(getattr(batch, n))).to(dev)
        return dict(T=T, essence=F.normalize(e.float(), dim=-1), phi=F.normalize(p, dim=-1),
                    in_values=g('in_role_values'),
                    in_roles=torch.from_numpy(batch.in_roles.astype(np.int64)).to(dev),
                    out_slot=torch.from_numpy(batch.out_slot_regs.astype(np.int64)).to(dev),
                    out_values=torch.from_numpy(batch.out_values.astype(np.int64)).to(dev),
                    mask=g('out_regs_valid'), n_out=int(max_ni))

    erng = np.random.default_rng(4242)
    held = []
    with open(HELDOUT, 'rb') as f:
        for i, b in enumerate(RVT_FORMAT.reader(f, Batch)):
            if i >= 8:
                break
            held.append(tensors(b, extra_draws(chunks_of(b), erng, 2)))

    def score(k):
        hit = tot = 0
        with torch.no_grad():
            for d in held:
                n = d['n_out']
                pred = vp_predict(wrap(heads[k]), d['T'], d[k], d['in_values'], d['in_roles'], n)
                valid = (d['out_slot'][:, :n] != AUX_CE_IGNORE) & d['mask'].unsqueeze(-1)
                slot, _ = vp_assignment(_vp_cost(pred, d['out_values'][:, :, :n], 0.2), valid.float())
                ok = ((vp_aligned(pred, slot)[..., :32] > 0)
                      == _value_bits(d['out_values'][:, :, :n]).bool()).all(-1)
                hit += int((ok & valid[:, None, :]).sum())
                tot += int(valid.sum()) * ok.shape[1]
        return hit / tot

    ctx = mp.get_context('fork')
    q = ctx.Queue(maxsize=64)
    procs = [ctx.Process(target=worker, args=(1000 + i, q), daemon=True) for i in range(24)]
    for p in procs:
        p.start()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        d = tensors(*q.get())
        for k, h in heads.items():
            loss = vp_loss(wrap(h), d['T'], d[k], d['in_values'], d['out_slot'], d['in_roles'],
                           d['out_values'], d['mask'], n_out=d['n_out'])
            opts[k].zero_grad()
            loss.backward()
            opts[k].step()
        if step % 5000 == 0 or step == STEPS:
            print(f'step {step:6d}  held-out vp exact: essence head {100 * score("essence"):.2f}%   '
                  f'Φ ({K}-draw mean) head {100 * score("phi"):.2f}%   '
                  f'({(time.time() - t0) / step * 1000:.0f} ms/step)', flush=True)
    for p in procs:
        p.terminate()


if __name__ == '__main__':
    main()
