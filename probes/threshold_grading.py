#!/usr/bin/env python3
"""Whether a T1 grades comparison thresholds: `SLTI x,k` against `SLTI
x,k+dk` disagree exactly on the inputs in [k, k+dk), so a graded space puts
them apart in proportion to how likely such an input is.

  essence   chord between the two essences, for dk in 1, 17, 63, split by
            whether a fixed witness value lies in [k, k+dk) (a staircase
            shows as a jump at those values), and the rank correlation over
            all (k, dk) of the chord with the true disagreement probability
            under the behaviour anchor's input distribution, over dk in 1,
            3, 17, 63, 255 — gaps other than powers of two, which change one
            or two bits of the threshold and read close to a space that
            reads its bits (EXPERIMENT_LOG, "The behaviour anchor")
  anchor    the same chords between Φ's targets, each averaged over 8 draws
            of anchor states, beside Φ's own noise: one threshold against
            itself on independent draws

Usage: threshold_grading.py <t1_encoder.pt> [n_thresholds]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from compressor.model import instruction_wiring
from datagen import draw_anchor_states
from datagen.anchor_states import _draw_joint
from datagen.batch import build_targets, pack_batch, _make_valid_chunk
from datagen.compare import witness_states
from emulator import Instruction as I
from scripts._common import load_frozen_encoder, resolve_device
from tokenizer import encode_instruction, PAD

PATH = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
dev = resolve_device('auto')
t1 = load_frozen_encoder(PATH, dev)
rng = np.random.default_rng(0)
ks = rng.integers(-2000, 1900, N)
witness = witness_states().astype(np.int64)[:, 1:5].reshape(-1)
inputs = np.sort(_draw_joint(np.random.default_rng(7), 400000, 4).reshape(-1))


def slti(k):
    return [I('SLTI', 5, 6, int(k))]


def essences(ks):
    toks = [encode_instruction(slti(k)[0]) for k in ks]
    T = torch.tensor([t + [PAD] * (9 - len(t)) for t in toks], device=dev)
    w = torch.tensor([instruction_wiring(slti(k)[0]) for k in ks], device=dev)
    with torch.no_grad():
        _, e = t1.encode_state(T, T == PAD, w[:, 0], w[:, 1], w[:, 2])
    return F.normalize(e.float(), dim=-1)


def anchors(ks, draws=8):
    rows = [_make_valid_chunk(slti(k)) for k in ks]
    total = 0
    for _ in range(draws):
        aux, ov, oiv, orv = build_targets(
            rows, lambda n: np.stack([draw_anchor_states(rng, 2) for _ in range(n)]), 1,
            anchor_rng=rng)
        b = pack_batch(rows, target_B=len(rows), target_max_tokens=9, target_max_n_instrs=1,
                       out_values=ov, in_role_values=oiv, out_regs_valid=orv, aux_payload=aux)
        t = lambda name: torch.from_numpy(getattr(b, name)).to(dev)
        with torch.no_grad():
            a = t1.anchor(t('fr_in'), t('fr_change'), t('fr_wo'), t('fr_weight'), t('n_wo').long())
        total = total + F.normalize(a.float(), dim=-1)
    return F.normalize(total, dim=-1)


def p_disagree(k, dk):
    return (np.searchsorted(inputs, k + dk) - np.searchsorted(inputs, k)) / len(inputs)


base = essences(ks)
chords, probs = [], []
print(f'{PATH}\n\nessence chord, SLTI k vs k+dk ({N} thresholds)')
for dk in (1, 3, 17, 63, 255):
    c = (base - essences(ks + dk)).norm(dim=-1).cpu().numpy()
    chords.append(c)
    probs.append(np.array([p_disagree(int(k), dk) for k in ks]))
    if dk in (1, 17, 63):
        cell = np.array([not np.any((witness >= k) & (witness < k + dk)) for k in ks])
        print(f'  k+{dk:<3d} {c.mean():.4f}   no witness value between: {c[cell].mean():.4f} '
              f'({cell.mean():.0%} of k)   one between: '
              f'{c[~cell].mean() if (~cell).any() else float("nan"):.4f}')
rho = spearmanr(np.concatenate(chords), np.concatenate(probs)).correlation
print(f'  rank correlation with the true disagreement probability: {rho:.3f}')

a = anchors(ks)
print('\nanchor chord, each target averaged over 8 draws')
for dk in (1, 17, 63, 511):
    print(f'  k+{dk:<3d} {(a - anchors(ks + dk)).norm(dim=-1).mean():.4f}')
print(f'  noise (k against itself, independent draws): {(a - anchors(ks)).norm(dim=-1).mean():.4f}')
