"""The behaviour anchor's aimed draw: its weights make it an unbiased estimate
of the anchor's input distribution, and it aims only at thresholds an input
register is compared against."""
import numpy as np

from datagen.anchor_states import _draw_joint, aimed_states, joint_prob, value_prob
from datagen.compare import _input_thresholds
from emulator import Instruction as I


def test_the_weighted_aimed_draw_estimates_the_unaimed_expectation():
    """For slivers the plain draw almost never reaches, and for a tie, the
    weighted mean under the aimed draw matches the plain draw's frequency,
    while the aimed draw lands in the sliver thousands of times more often."""
    rng = np.random.default_rng(0)
    n = 400_000
    plain = _draw_joint(rng, n, 2)
    x, w = aimed_states(rng, n, 2, [(0, 600), (1, -37)])
    for k, dk in ((600, 16), (590, 64), (-37, 4)):
        col = 1 if k == -37 else 0
        f_p = ((plain[:, col] >= k) & (plain[:, col] < k + dk)).mean()
        hit = (x[:, col] >= k) & (x[:, col] < k + dk)
        assert abs((w * hit).mean() - f_p) < 4 * np.sqrt(f_p / n) + 1e-6, (k, dk)
        if f_p < 1e-3:               # a sliver the plain draw rarely reaches
            assert hit.mean() > 50 * f_p
    assert abs((w * (x[:, 0] == x[:, 1])).mean() - (plain[:, 0] == plain[:, 1]).mean()) < 0.003
    assert w.max() <= 2.0 + 1e-9 and abs(w.mean() - 1) < 0.01


def test_the_joint_probability_is_a_distribution():
    """Over a grid holding every value the tie structure links, p sums to
    the grid's share under the per-position distribution."""
    v = np.arange(-70, 70)
    xx = np.stack(np.meshgrid(v, v, indexing='ij'), -1).reshape(-1, 2)
    p_grid = joint_prob(xx).sum()
    m = value_prob(v).sum()
    # Independent mass m², plus tie mass for pairs inside the grid.
    assert m ** 2 * 0.7 < p_grid < m


def test_thresholds_are_comparisons_of_an_input_register():
    roles = [6]
    assert _input_thresholds([I('SLTI', 5, 6, 600)], roles) == [(0, 600)]
    assert _input_thresholds([I('SLTIU', 5, 6, -3)], roles) == [(0, -3)]
    # A comparison of a computed value names no input threshold.
    assert _input_thresholds([I('ADDI', 6, 6, 1), I('SLTI', 5, 6, 600)], roles) == []
