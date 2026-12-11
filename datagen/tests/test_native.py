"""The Rust per-chunk records (datagen/native) against the Python
implementation: whole batches built both ways, every field compared. Integer
fields must match exactly; float fields to the platform's log1p (numpy's and
libm's can differ in the last bit on an AVX-512 machine)."""

import dataclasses
import types

import numpy as np
import pytest

from datagen import compare
from datagen.__main__ import _build_batches_iter

pytestmark = pytest.mark.skipif(compare._native_module is None,
                                reason='datagen_native is not built')


def _batches(monkeypatch, native, rule, config, n=1):
    monkeypatch.setenv('DATAGEN_NATIVE', '1' if native else '0')
    cfg = types.SimpleNamespace(rule=rule, heldout_anchors=False, n_states=8, config=config,
                                batch_size=32, max_invalid_window=32)
    it = _build_batches_iter(cfg, 5)
    return [next(it) for _ in range(n)]


@pytest.mark.parametrize('rule,config', [
    ('single', 'configs/instr_alu_writers_degen025_aim050_nb16.json'),
    ('cap=2', 'configs/instr_alu_writers_chain010_degen025_aim050_nb16.json'),
])
def test_native_batches_match_python(monkeypatch, rule, config):
    py = _batches(monkeypatch, False, rule, config)
    rs = _batches(monkeypatch, True, rule, config)
    for a, b in zip(py, rs):
        for f in dataclasses.fields(a):
            x, y = np.asarray(getattr(a, f.name)), np.asarray(getattr(b, f.name))
            assert x.shape == y.shape, f.name
            if np.issubdtype(x.dtype, np.floating):
                np.testing.assert_allclose(y, x, rtol=1e-6, atol=1e-7, err_msg=f.name)
            else:
                np.testing.assert_array_equal(y, x, err_msg=f.name)
