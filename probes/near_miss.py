#!/usr/bin/env python3
"""Near-miss essence distances of a frozen T1: how far apart it puts pairs of
instructions that compute DIFFERENT functions, differing by a little or by a
lot, against what the behavioral distance asks for.

Rows, 2,000 pairs each, registers drawn at random and shared within a pair:
  ADDI k vs k+d for d in 1, 3, 17, 100, 511, 512, 700; ADD vs SUB; SLLI 3 vs
  SLLI 4. A power-of-two gap (512) changes one or two bits of the constant
  and a generic one (511, 700) changes many, while their behavioral targets
  are nearly equal: a space that reads the constant's bits rather than its
  value puts 512 far inside 511, so read the generic gaps for grading.
Each row reports the mean chord distance between unit-normalized essences and
its target: the chord √(2d) `distance_loss` trains toward, d the behavioral distance
(`register_distance_targets`, `compressor/train.py`), computed on the same pairs.
A graded space keeps k+1 well inside k+700.

Usage: near_miss.py <t1_run_dir> [<t1_run_dir> ...]
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/tophy/Projects/riscv-thoughts')

from compressor.model import instruction_wiring
from compressor.train import register_distance_targets
from datagen import draw_anchor_states
from datagen.batch import build_targets, pack_batch, _make_valid_chunk
from emulator import Instruction as I
from scripts._common import load_frozen_encoder
from tokenizer import encode_instruction, PAD

N = 2000


def _grid(instrs):
    toks = [encode_instruction(i) for i in instrs]
    L = max(map(len, toks))
    tok = torch.full((len(instrs), L), PAD)
    pad = torch.ones(len(instrs), L, dtype=torch.bool)
    for j, t in enumerate(toks):
        tok[j, :len(t)] = torch.tensor(t)
        pad[j, :len(t)] = False
    return tok, pad


def encode(t1, instrs):
    tok, pad = _grid(instrs)
    w = torch.tensor([instruction_wiring(i) for i in instrs])
    with torch.no_grad():
        e = t1.encode_state(tok.cuda(), pad.cuda(), w[:, 0].cuda(), w[:, 1].cuda(), w[:, 2].cuda())[1]
    return F.normalize(e.float(), dim=-1)


def target(a, b, per=200):
    """The target chord √(2d) of each pair (a[i], b[i]), d their behavioral
    distance, built from packed batches as the trainer builds it."""
    rng = np.random.default_rng(0)
    chords = []
    for s in range(0, len(a), per):
        rows = [_make_valid_chunk([i]) for i in a[s:s + per] + b[s:s + per]]
        aux, ov, oiv, orv = build_targets(
            rows, lambda k: np.stack([draw_anchor_states(rng, 1) for _ in range(k)]), 1)
        bt = pack_batch(rows, target_B=len(rows), target_max_tokens=9,
                        target_max_n_instrs=1, out_values=ov, in_role_values=oiv,
                        out_regs_valid=orv, aux_payload=aux)
        dt = {'rf_wo_free': torch.float32, 'rf_pos': torch.int32, 'rf_wo': torch.int32}
        D = register_distance_targets(*[torch.from_numpy(getattr(bt, k)).to(dt.get(k, torch.int64))
                                        for k in ('rf_pos', 'rf_pos_zero', 'rf_pos_one', 'rf_wo',
                                                  'rf_wo_zero', 'rf_wo_one', 'rf_wo_free', 'n_wo')])
        n = len(rows) // 2
        chords.append(torch.sqrt(2.0 * torch.stack([D[i, n + i] for i in range(n)])))
    return float(torch.cat(chords).mean())


def pairs():
    rng = np.random.default_rng(0)
    r = lambda: [int(x) for x in rng.integers(1, 32, 3)]
    k = rng.integers(-2000, 1400, N)
    out = {}
    for d in (1, 3, 17, 100, 511, 512, 700):
        a, b = [], []
        for kk in k:
            rd, rs, _ = r()
            a.append(I('ADDI', rd, rs, int(kk)))
            b.append(I('ADDI', rd, rs, int(kk) + d))
        out[f'ADDI k vs k+{d}'] = (a, b)
    a, b = [], []
    for _ in range(N):
        rd, x, y = r()
        y = y if y != x else (x % 31) + 1
        a.append(I('ADD', rd, x, y))
        b.append(I('SUB', rd, x, y))
    out['ADD vs SUB'] = (a, b)
    a, b = [], []
    for _ in range(N):
        rd, x, _ = r()
        a.append(I('SLLI', rd, x, 3))
        b.append(I('SLLI', rd, x, 4))
    out['SLLI 3 vs SLLI 4'] = (a, b)
    return out


rows = pairs()
targets = {name: target(a, b) for name, (a, b) in rows.items()}
print('target  ' + '  '.join(f'{name} {t:.4f}' for name, t in targets.items()))
for path in sys.argv[1:]:
    t1 = load_frozen_encoder(path.rstrip('/') + '/encoder.pt', 'cuda')
    print(f'{path.rstrip("/").split("/")[-1]:24s}' + '  '.join(
        f'{name} {float((encode(t1, a) - encode(t1, b)).norm(dim=-1).mean()):.4f}'
        for name, (a, b) in rows.items()))
