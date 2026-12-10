"""The behaviour anchor's input distribution, and a draw from it aimed at a
chunk's thresholds with importance weights.

The anchor is the expectation, under an input distribution p over the values
on a chunk's input positions, of a learned encoding of each state's inputs and
outputs. Two functions that differ only on a sliver of inputs — `SLTI x,k`
against `SLTI x,k+16` — differ in that expectation by about p(sliver), which a
draw from p itself almost never reaches. So each row's states come from a
proposal q that also draws the input a threshold compares near the threshold,
and each state carries the weight p(x) / q(x): the weighted mean has the same
expectation whatever q a spelling chose, so equivalent chunks keep one
target in expectation.

p and q both have closed-form probabilities. Under p each position's value
comes independently from the anchor draw's value classes
(`datagen.compare._ANCHOR_MIX`), except that with probability TIE_RATE one
pair of positions is tied: equal, a few apart, or negated a few apart. Under q
a fraction AIM of states draw one threshold's input at a log-spaced offset
from it, every other position from the per-position distribution; the rest
come from p, which bounds every weight by 1 / (1 - AIM).
"""
import numpy as np

from .compare import _ANCHOR_MIX, _BOUNDARY_VALUES

AIM = 0.5
TIE_RATE = 0.3
# Tied pairs: (probability, offsets): x_j = x_i + d, or x_j = -x_i + d.
_EQUAL, _NEAR, _NEGATED = 0.5, 0.25, 0.25
_NEAR_D = np.array([-3, -2, -1, 1, 2, 3])
_NEG_D = np.arange(-3, 4)
# Offsets from a threshold: 0 with probability _AT, else |d| in 1.._D_MAX with
# probability proportional to 1/|d| (log-uniform), either sign.
_AT, _D_MAX = 0.25, 2047
_D = np.arange(1, _D_MAX + 1)
_D_P = (1.0 / _D) / (1.0 / _D).sum()
_D_CDF = np.cumsum(_D_P)

_W = dict(_ANCHOR_MIX)
_POW2 = {}
for _e in range(31):
    for _s in (-1, 1):
        for _o in (-1, 0, 1):
            _v = _s * (1 << _e) + _o
            _POW2[_v] = _POW2.get(_v, 0) + 1.0 / (31 * 2 * 3)
_POW2_V = np.array(sorted(_POW2), dtype=np.int64)
_POW2_P = np.array([_POW2[v] for v in _POW2_V])
_BOUND_V = np.unique(_BOUNDARY_VALUES)
_BOUND_P = np.array([np.sum(_BOUNDARY_VALUES == v) for v in _BOUND_V]) / len(_BOUNDARY_VALUES)


def _wrap(v):
    """int64 -> the int32 value with the same low 32 bits."""
    v = v & 0xFFFFFFFF
    return np.where(v >= 1 << 31, v - (1 << 32), v)


def _lookup(table_v, table_p, v):
    i = np.clip(np.searchsorted(table_v, v), 0, len(table_v) - 1)
    return np.where(table_v[i] == v, table_p[i], 0.0)


def value_prob(v):
    """The per-position probability of each int32 value in `v`."""
    v = np.asarray(v, dtype=np.int64)
    return (_W['zero'] * (v == 0)
            + _W['small'] * ((v >= -64) & (v < 64)) / 128
            + _W['mid'] * ((v >= -4096) & (v < 4096)) / 8192
            + _W['boundary'] * _lookup(_BOUND_V, _BOUND_P, v)
            + _W['pow2'] * _lookup(_POW2_V, _POW2_P, v)
            + _W['uniform'] * 2.0 ** -32)


def _draw_values(rng, shape):
    names = [n for n, _ in _ANCHOR_MIX]
    w = np.array([p for _, p in _ANCHOR_MIX])
    cls = rng.choice(len(w), size=shape, p=w / w.sum())
    pow2 = rng.choice(_POW2_V, size=shape, p=_POW2_P)
    by = {'zero': np.zeros(shape, np.int64),
          'small': rng.integers(-64, 64, size=shape),
          'mid': rng.integers(-4096, 4096, size=shape),
          'boundary': rng.choice(_BOUNDARY_VALUES, size=shape),
          'pow2': pow2,
          'uniform': rng.integers(-(1 << 31), 1 << 31, size=shape)}
    out = np.zeros(shape, np.int64)
    for i, n in enumerate(names):
        out = np.where(cls == i, by[n], out)
    return out


def _offset_prob(d):
    a = np.abs(d)
    p = np.where(a <= _D_MAX, (1 - _AT) * 0.5 * _D_P[np.clip(a, 1, _D_MAX) - 1], 0.0)
    return np.where(d == 0, _AT, p)


def _draw_offsets(rng, n):
    a = _D[np.searchsorted(_D_CDF, rng.random(n))]
    d = a * rng.choice([-1, 1], size=n)
    return np.where(rng.random(n) < _AT, 0, d)


def _pairs(P):
    return [(i, j) for i in range(P) for j in range(i + 1, P)]


def joint_prob(x):
    """p of each state in `x` (n, P) int64."""
    n, P = x.shape
    m = value_prob(x)                                         # (n, P)
    p = (1 - TIE_RATE) * m.prod(1)
    pairs = _pairs(P)
    for i, j in pairs:
        d = _wrap(x[:, j] - x[:, i])
        e = _wrap(x[:, j] + x[:, i])
        rel = (_EQUAL * (d == 0) + _NEAR / len(_NEAR_D) * np.isin(d, _NEAR_D)
               + _NEGATED / len(_NEG_D) * np.isin(e, _NEG_D))
        rest = np.prod(np.delete(m, j, axis=1), axis=1)
        p = p + TIE_RATE / len(pairs) * rel * rest
    return p


def _draw_joint(rng, n, P):
    x = _draw_values(rng, (n, P))
    pairs = _pairs(P)
    tie = rng.random(n) < TIE_RATE
    which = rng.integers(len(pairs), size=n)
    kind = rng.choice(3, size=n, p=[_EQUAL, _NEAR, _NEGATED])
    for r in np.nonzero(tie)[0]:
        i, j = pairs[which[r]]
        if kind[r] == 0:
            x[r, j] = x[r, i]
        elif kind[r] == 1:
            x[r, j] = _wrap(x[r, i] + rng.choice(_NEAR_D))
        else:
            x[r, j] = _wrap(-x[r, i] + rng.choice(_NEG_D))
    return x


def aimed_states(rng, n, P, thresholds):
    """(x (n, P) int64, weights (n,) float64): n states over P input
    positions from the proposal aimed at `thresholds`, a list of (position,
    value) — a comparison of that input against that value — and each state's
    weight p(x) / q(x). With no thresholds q is p and every weight is 1."""
    x = _draw_joint(rng, n, P)
    if not thresholds:
        return x, np.ones(n)
    C = len(thresholds)
    aimed = np.nonzero(rng.random(n) < AIM)[0]
    if len(aimed):
        c = rng.integers(C, size=len(aimed))
        x[aimed] = _draw_values(rng, (len(aimed), P))
        pos = np.array([thresholds[k][0] for k in c])
        val = np.array([thresholds[k][1] for k in c], dtype=np.int64)
        x[aimed, pos] = _wrap(val + _draw_offsets(rng, len(aimed)))
    p = joint_prob(x)
    m = value_prob(x)
    q_aim = np.zeros(n)
    for pos, val in thresholds:
        rest = np.prod(np.delete(m, pos, axis=1), axis=1)
        q_aim += _offset_prob(_wrap(x[:, pos] - val)) * rest / C
    return x, p / ((1 - AIM) * p + AIM * q_aim)
