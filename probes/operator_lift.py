#!/usr/bin/env python3
"""Whether single instructions can be linear operators on a learned value
embedding, so that a chain's description is the product of its instructions'
operators (EXPERIMENT_LOG, phase 17, finding 63).

Learns ψ (an MLP from the 32 bits), a decoder, and a hypernetwork from
(opcode, immediate) to an M×(M+1) operator K on [ψ; 1], trained on single
unary I-type instructions at structured values, with K ψ(x) ≈ ψ(f(x))
weighted LAM beside exact decoding. Scores exact decoding through operator
products at chain depths 1–3, and the operator distance of a fold against
its result and against a near-miss. Trains its own model; reads no run.

Usage: operator_lift.py [M] [steps] [ops,comma,separated] [LAM]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datagen.compare import draw_anchor_states

M32 = (1 << 32) - 1


def s32(x):
    x = x & M32
    return torch.where(x >= (1 << 31), x - (1 << 32), x)


def u32(x):
    return x & M32


R_OPS = ['ADD', 'SUB', 'SLL', 'SLT', 'SLTU', 'XOR', 'SRL', 'SRA', 'OR', 'AND']
I_OPS = ['ADDI', 'SLTI', 'SLTIU', 'XORI', 'ORI', 'ANDI', 'SLLI', 'SRLI', 'SRAI']
SH_I = {'SLLI', 'SRLI', 'SRAI'}


def r_op(op, a, b):
    if op == 'ADD': return s32(a + b)
    if op == 'SUB': return s32(a - b)
    if op == 'SLL': return s32(a << (b & 31))
    if op == 'SLT': return (a < b).long()
    if op == 'SLTU': return (u32(a) < u32(b)).long()
    if op == 'XOR': return s32(a ^ b)
    if op == 'SRL': return s32(u32(a) >> (b & 31))
    if op == 'SRA': return s32(a >> (b & 31))
    if op == 'OR': return s32(a | b)
    if op == 'AND': return s32(a & b)
    raise KeyError(op)


def i_op(op, a, imm):
    """imm: tensor (same shape as a) holding the immediate (12-bit signed, or shamt)."""
    if op == 'ADDI': return s32(a + imm)
    if op == 'SLTI': return (a < imm).long()
    if op == 'SLTIU': return (u32(a) < u32(imm)).long()
    if op == 'XORI': return s32(a ^ imm)
    if op == 'ORI': return s32(a | imm)
    if op == 'ANDI': return s32(a & imm)
    if op == 'SLLI': return s32(a << imm)
    if op == 'SRLI': return s32(u32(a) >> imm)
    if op == 'SRAI': return s32(a >> imm)
    raise KeyError(op)

torch.manual_seed(0)
dev = 'cuda'
M = int(sys.argv[1]) if len(sys.argv) > 1 else 256
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
OPS = sys.argv[3].split(',') if len(sys.argv) > 3 else I_OPS
LAM = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1

rng = np.random.default_rng(0)
pool = torch.from_numpy(draw_anchor_states(rng, 200000)[:, 1:].reshape(-1).astype(np.int64)).to(dev)
pool_eval = torch.from_numpy(draw_anchor_states(np.random.default_rng(99), 20000)[:, 1:].reshape(-1).astype(np.int64)).to(dev)
SH = torch.arange(32, device=dev)


def bits(x):  # (..,) -> (.., 32) in {0,1}
    return ((u32(x).unsqueeze(-1) >> SH) & 1).float()


class Psi(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(32, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, M))
    def forward(s, x):
        return s.f(bits(x) * 2 - 1)


class Dec(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(M, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 32))
    def forward(s, z):
        return s.f(z)


class Hyper(nn.Module):
    """(op index, imm) -> K, (M, M+1)."""
    def __init__(s, n_ops):
        super().__init__()
        s.op = nn.Embedding(n_ops, 256)
        s.f = nn.Sequential(nn.Linear(256 + 32, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
                            nn.Linear(1024, M * (M + 1)))
        nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
        s.register_buffer('eye', torch.cat([torch.eye(M), torch.zeros(M, 1)], 1))
    def forward(s, op, imm):
        h = torch.cat([s.op(op), bits(imm) * 2 - 1], -1)
        return s.f(h).view(-1, M, M + 1) + s.eye


def apply(K, z):
    z1 = torch.cat([z, torch.ones_like(z[..., :1])], -1)
    return torch.einsum('bij,bj->bi', K, z1)


psi, dec, hyp = Psi().to(dev), Dec().to(dev), Hyper(len(OPS)).to(dev)
opt = torch.optim.AdamW([*psi.parameters(), *dec.parameters(), *hyp.parameters()], lr=3e-4, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=STEPS, pct_start=0.05)


def draw(n, p):
    opi = torch.randint(len(OPS), (n,), device=dev)
    imm = torch.randint(-2048, 2048, (n,), device=dev)
    sh = torch.randint(0, 32, (n,), device=dev)
    is_sh = torch.tensor([o in SH_I for o in OPS], device=dev)[opi]
    imm = torch.where(is_sh, sh, imm)
    x = p[torch.randint(len(p), (n,), device=dev)]
    return opi, imm, x


def truth(opi, imm, x):
    y = torch.zeros_like(x)
    for k, o in enumerate(OPS):
        m = opi == k
        if m.any():
            y[m] = i_op(o, x[m], imm[m])
    return y


B = 4096
t0 = time.time()
for step in range(STEPS):
    opi, imm, x = draw(B, pool)
    y = truth(opi, imm, x)
    K = hyp(opi, imm)
    zx, zy = psi(x), psi(y)
    zp = apply(K, zx)
    l_dec = F.binary_cross_entropy_with_logits(dec(zx), bits(x)) + F.binary_cross_entropy_with_logits(dec(zy), bits(y))
    l_op = F.binary_cross_entropy_with_logits(dec(zp), bits(y))
    l_k = ((zp - zy) ** 2).mean() / (zy.detach() ** 2).mean().clamp(min=1e-6)
    loss = l_dec + l_op + LAM * l_k
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([*psi.parameters(), *dec.parameters(), *hyp.parameters()], 1.0)
    opt.step(); sched.step()
    if step % 2000 == 0 or step == STEPS - 1:
        print(f'{step:6d} dec {l_dec.item():.4f} op {l_op.item():.4f} koop {l_k.item():.4f}  {time.time()-t0:.0f}s', flush=True)


@torch.no_grad()
def score(depth, n=200000):
    exact_by_op = {}
    tot = 0
    for _ in range(n // 20000):
        x = pool_eval[torch.randint(len(pool_eval), (20000,), device=dev)]
        z, y = psi(x), x
        ops = []
        for d in range(depth):
            opi, imm, _ = draw(20000, pool_eval)
            y = truth(opi, imm, y)
            z = apply(hyp(opi, imm), z)
            ops.append(opi)
        ok = ((dec(z) > 0).float() == bits(y)).all(-1)
        tot += ok.sum().item()
        for k, o in enumerate(OPS):
            m = ops[-1] == k
            exact_by_op.setdefault(o, [0, 0]); exact_by_op[o][0] += ok[m].sum().item(); exact_by_op[o][1] += m.sum().item()
    print(f'depth {depth}: exact {tot / n:.5f}  ' + ' '.join(f'{o}:{a/b:.4f}' for o, (a, b) in exact_by_op.items()))


for d in (1, 2, 3):
    score(d)


@torch.no_grad()
def opdist(o1, i1, o2, i2, o3, i3):
    """relative ||K(o2,i2) K(o1,i1) - K(o3,i3)|| measured on the value manifold."""
    x = pool_eval[:50000]
    z = psi(x)
    f = lambda o, i, zz: apply(hyp(torch.full((len(x),), OPS.index(o), device=dev), torch.full((len(x),), i, device=dev)), zz)
    a = f(o2, i2, f(o1, i1, z)); b = f(o3, i3, z)
    return ((a - b).norm(dim=-1) / b.norm(dim=-1)).mean().item()


if all(o in OPS for o in ('SLLI', 'ADDI')):
    print('SLLI1;SLLI1 vs SLLI2', opdist('SLLI', 1, 'SLLI', 1, 'SLLI', 2), ' vs SLLI3', opdist('SLLI', 1, 'SLLI', 1, 'SLLI', 3))
    print('ADDI5;ADDI7 vs ADDI12', opdist('ADDI', 5, 'ADDI', 7, 'ADDI', 12), ' vs ADDI13', opdist('ADDI', 5, 'ADDI', 7, 'ADDI', 13))
    print('ANDI255;ANDI15 vs ANDI15', opdist('ANDI', 255, 'ANDI', 15, 'ANDI', 15), ' vs ANDI7', opdist('ANDI', 255, 'ANDI', 15, 'ANDI', 7))
