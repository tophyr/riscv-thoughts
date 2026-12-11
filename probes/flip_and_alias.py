#!/usr/bin/env python3
"""Two failures the scorecards report, taken apart.

  negation flip   `SUB t,a,b ; SUB t,x0,t` against its equivalent
                  `SUB t,b,a`, at anchor states drawn as in training: the
                  fraction of (chunk, state) pairs the trained vp head
                  evaluates exactly, split by whether the two inputs are
                  equal (where a − b and b − a agree); whether wrong answers
                  are the sign-flipped a − b or near misses (bits wrong of
                  32); and whether the two spellings hand the head a and b at
                  the same canonical positions.
  aliasing        `frame_scorecard.py`'s aliasing control (one register-
                  register instruction's two sources made one register, or
                  one made two) against unrelated chunks, both drawn as the
                  scorecard draws them: the behavioral-distance target chord,
                  Φ's chord (averaged over 4 draws) and the essence's, overall
                  and by target. Φ short of its target, with the essence on Φ,
                  is Φ's placement; unrelated pairs at the same target tell
                  whether it is specific to aliasing.

Usage: flip_and_alias.py <t2_dir> <t1_encoder.pt> [n_chunks]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F

import phi_agreement as pa
from compressor.train import _vp_cost, vp_aligned, vp_assignment, vp_predict
from emulator import Instruction as I
from novel_equivalences import sample

M32 = (1 << 32) - 1
R_OPS = ['ADD', 'SUB', 'SLL', 'SLT', 'SLTU', 'XOR', 'SRL', 'SRA', 'OR', 'AND']
I_OPS = ['ADDI', 'SLTI', 'SLTIU', 'XORI', 'ORI', 'ANDI']
SH_OPS = ['SLLI', 'SRLI', 'SRAI']
rng = np.random.default_rng(0)


def evaluated(chunks, inputs_of):
    """Per (chunk, state): the true output, the head's prediction, inputs a
    and b, and each chunk's canonical positions of a and b."""
    d = pa.staged(pa.pack(chunks))
    T, e = pa.encode(d)
    valid = (d['out_slot'][:, :2] >= 0) & d['vp_mask'].bool().unsqueeze(-1)
    with torch.no_grad():
        pred = vp_predict(pa.t2, T, e, d['in_values'], d['in_roles'], 2)
        slot, _ = vp_assignment(_vp_cost(pred, d['out_values'][:, :, :2], 0.2), valid.float())
        bits = (vp_aligned(pred, slot)[..., :32] > 0).long()
    pred = (bits << torch.arange(32, device=pa.dev)).sum(-1)[:, :, 0].cpu().numpy() & M32
    truth = d['out_values'][:, :, 0].cpu().numpy().astype(np.int64) & M32
    roles = d['in_roles'].cpu().numpy()
    vals = d['in_values'].cpu().numpy().astype(np.int64) & M32
    pos = [(list(roles[r]).index(a), list(roles[r]).index(b))
           for r, (a, b) in enumerate(map(inputs_of, chunks))]
    A = np.stack([vals[r, :, i] for r, (i, _) in enumerate(pos)])
    B = np.stack([vals[r, :, j] for r, (_, j) in enumerate(pos)])
    return truth, pred, A, B, pos


def negation_flip(n):
    trip = [sample('neg_flip') for _ in range(n)]
    spellings = [('SUB t,a,b ; SUB t,x0,t', [t[0] for t in trip], lambda c: (c[0].args[1], c[0].args[2])),
                 ('SUB t,b,a', [t[1] for t in trip], lambda c: (c[0].args[2], c[0].args[1]))]
    print(f'negation flip ({n} chunks per spelling, 8 states each)')
    positions = []
    for name, chunks, inputs_of in spellings:
        truth, pred, A, B, pos = evaluated(chunks, inputs_of)
        assert np.array_equal(truth, (B - A) & M32)
        ok, eq = pred == truth, A == B
        flipped = pred == ((A - B) & M32)
        wrong = ~ok & ~eq
        off = np.array([bin(int(x)).count('1') for x in (pred ^ truth)[~ok]] or [0])
        print(f'  {name:24s} exact {ok.mean():.3f}; a = b on {eq.mean():.3f} of states, exact there '
              f'{ok[eq].mean():.3f}, elsewhere {ok[~eq].mean():.3f}; wrong answers equal to a − b '
              f'{flipped[wrong].mean() if wrong.any() else 0:.3f}, bits wrong median '
              f'{np.median(off):.0f} / 90th pct {np.percentile(off, 90):.0f}')
        positions.append(pos)
    same = np.mean([p == q for p, q in zip(*positions)])
    print(f'  a and b at the same canonical positions in both spellings: {same:.3f}')


def rand_instr():
    kind = rng.integers(3)
    rd = int(rng.integers(1, 32))
    rs1, rs2 = (int(x) for x in rng.integers(1, 32, 2))
    if kind == 0:
        return I(R_OPS[rng.integers(len(R_OPS))], rd, rs1, rs2)
    if kind == 1:
        return I(I_OPS[rng.integers(len(I_OPS))], rd, rs1, int(rng.integers(-2048, 2048)))
    return I(SH_OPS[rng.integers(len(SH_OPS))], rd, rs1, int(rng.integers(0, 32)))


def alias(c):
    idx = [i for i, ins in enumerate(c) if ins.opcode in R_OPS]
    if not idx:
        return None
    i = int(rng.choice(idx))
    a = list(c[i].args)
    a[2] = int(rng.choice([r for r in range(1, 32) if r != a[1]])) if a[1] == a[2] else a[1]
    d = list(c)
    d[i] = I(d[i].opcode, *a)
    return d


def aliasing(n):
    base, var = [], []
    while len(base) < n:
        c = [rand_instr(), rand_instr()]
        v = alias(c)
        if v is not None:
            base.append(c)
            var.append(v)
    other = [[rand_instr(), rand_instr()] for _ in range(n)]
    chord = lambda a, b: (a - b).norm(dim=-1)
    unit = lambda d: F.normalize(pa.encode(d)[1].detach().float(), dim=-1)
    print(f'\naliasing ({n} pairs each; chords: target / Φ / essence)')
    for name, P, Q in (('aliasing control', base, var), ('unrelated', base, other)):
        dp, dq = pa.staged(pa.pack(P)), pa.staged(pa.pack(Q))
        target = pa.targets(P, Q).cpu().numpy()
        phi = chord(pa.phi_mean(P, dp, 4), pa.phi_mean(Q, dq, 4)).cpu().numpy()
        ess = chord(unit(dp), unit(dq)).cpu().numpy()
        print(f'  {name:16s} {target.mean():.3f} / {phi.mean():.3f} / {ess.mean():.3f}')
        for lo, hi in ((0, 0.5), (0.5, 0.9), (0.9, 1.1), (1.1, 1.5)):
            m = (target >= lo) & (target < hi)
            if m.sum() >= 5:
                print(f'    target in [{lo}, {hi}): {m.sum():4d} pairs, target {target[m].mean():.3f}, '
                      f'Φ {phi[m].mean():.3f}')


if __name__ == '__main__':
    pa.setup(sys.argv[1], sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 384
    negation_flip(n)
    aliasing(2 * n)
