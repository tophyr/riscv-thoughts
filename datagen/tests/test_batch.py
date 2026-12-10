"""Tests for datagen.batch — Chunk + Batch containers, the
BinaryFormat machinery (RVT), pack helpers, and target construction."""

import io

import numpy as np
import pytest

from emulator import Instruction
from datagen.batch import (
    Chunk, Batch, RVT_FORMAT, BinaryFormat,
    pack_batch, padding_mask,
    generate_chunks, collect_into_batches, build_targets, AuxPayload,
    _make_valid_chunk, _make_invalid_chunk,
)
from datagen.compare import (
    draw_anchor_states, precompute_chunk,
    AUX_CE_IGNORE, N_REGS,
)
from datagen.generate import length_cap, single
from tokenizer import decode_instruction
from tokenizer.tokenizer import MAX_INSTR_TOKENS


def _instrs_to_chunk(instrs):
    return _make_valid_chunk(instrs)


def _pack(chunks, max_chunk_len=4):
    """Pack to a fixed shape the way production does — targets derived
    from a chunking-rule length cap (collect_into_batches' formula)."""
    return pack_batch(
        list(chunks),
        target_B=len(chunks),
        target_max_tokens=max_chunk_len * MAX_INSTR_TOKENS,
        target_max_n_instrs=max_chunk_len)


# ---------------------------------------------------------------------------
# pack_batch + padding_mask
# ---------------------------------------------------------------------------

def test_pack_basic():
    chunks = [
        _instrs_to_chunk([Instruction('ADDI', 1, 0, 5),
                          Instruction('ADD', 2, 1, 1)]),
        _instrs_to_chunk([Instruction('XOR', 3, 0, 0)]),
    ]
    batch = _pack(chunks)
    assert batch.tokens.shape[0] == 2
    assert batch.token_lens[0] > batch.token_lens[1]
    assert batch.valid.tolist() == [True, True]


def test_pack_rejects_empty():
    with pytest.raises(ValueError):
        _pack([])


def test_padding_mask():
    chunks = [
        _instrs_to_chunk([Instruction('ADDI', 1, 0, 5)]),
        _instrs_to_chunk([Instruction('ADD', 2, 3, 4),
                          Instruction('SUB', 5, 6, 7)]),
    ]
    batch = _pack(chunks)
    pm = padding_mask(batch)
    assert pm.shape == batch.tokens.shape
    # Row 0 is shorter; should have True (padded) past its token_len.
    n0 = int(batch.token_lens[0])
    assert not pm[0, :n0].any()
    assert pm[0, n0:].all()


def test_invalid_chunk_carries_no_instructions():
    ch = _make_invalid_chunk([5, 6, 7, 8])
    assert ch.valid is False
    assert ch.instructions is None
    assert ch.tokens == [5, 6, 7, 8]


def test_instr_lens_populated_for_valid_chunks():
    """Each row's instr_lens reflects per-instruction token counts;
    invalid rows are all-zero."""
    chunks = [
        _instrs_to_chunk([Instruction('ADDI', 1, 0, 5)]),               # 1 instr
        _instrs_to_chunk([Instruction('ADD', 2, 1, 1),
                          Instruction('SUB', 3, 1, 2)]),                # 2 instrs
        _make_invalid_chunk([5, 6, 7]),
    ]
    batch = _pack(chunks)
    # Row 0: one instruction, length matches its token count.
    assert batch.instr_lens[0, 0] == int(batch.token_lens[0])
    # Row 1: two instructions, sum matches token_lens.
    assert batch.instr_lens[1, 0] + batch.instr_lens[1, 1] == int(batch.token_lens[1])
    # Row 1: only first two slots populated.
    assert (batch.instr_lens[1, 2:] == 0).all()
    # Row 2: invalid, all-zero instr_lens.
    assert (batch.instr_lens[2] == 0).all()


# ---------------------------------------------------------------------------
# RVT binary I/O
# ---------------------------------------------------------------------------

def _sample_batch():
    rng = np.random.default_rng(0)
    anchors = draw_anchor_states(np.random.default_rng(0), 4)
    gen = collect_into_batches(
        generate_chunks(length_cap(2), rng),
        batch_size=8,
        draw_anchors=lambda k: draw_anchor_states(rng, k * 4).reshape(k, 4, -1),
        max_chunk_len=2,
    )
    return next(gen)


def test_round_trip():
    b = _sample_batch()
    buf = io.BytesIO()
    RVT_FORMAT.write_batch(buf, b)
    buf.seek(0)
    got = RVT_FORMAT.read_batch(buf, Batch)
    assert np.array_equal(b.tokens, got.tokens)
    assert np.array_equal(b.token_lens, got.token_lens)
    assert np.array_equal(b.valid, got.valid)
    assert np.array_equal(b.instr_lens, got.instr_lens)
    assert np.array_equal(b.in_slot_regs, got.in_slot_regs)
    assert np.array_equal(b.out_slot_regs, got.out_slot_regs)
    assert np.array_equal(b.out_values, got.out_values)
    assert np.array_equal(b.in_roles, got.in_roles)
    assert np.array_equal(b.in_role_values, got.in_role_values)

def _reexecuted(chunk, out_slot_regs, in_roles, in_role_values, n_out):
    """Each output's value re-executed from only the chunk's role-ordered
    input values the row ships, every other register 0: (n_anchors, n_out)."""
    from datagen.compare import to_ssa, live_nodes, _eval_ssa_numpy, AUX_CE_IGNORE
    ssa = to_ssa(chunk)
    A = in_role_values.shape[0]
    regs = np.zeros((A, 32), dtype=np.int32)
    for j, src in enumerate(in_roles.tolist()):
        if src != AUX_CE_IGNORE:
            regs[:, src] = in_role_values[:, j]
    out = _eval_ssa_numpy(ssa, len(chunk), regs, live_nodes(ssa))[0]
    got = np.zeros((A, n_out), dtype=np.int32)
    for k, r in enumerate(out_slot_regs[:n_out].tolist()):
        if r != AUX_CE_IGNORE:
            got[:, k] = out[:, r]
    return got


def test_each_output_ships_the_inputs_its_value_was_executed_from():
    """One structured draw per chunk, placed on its own input registers: the
    evaluator reads the chunk's input values in canonical role order from
    `in_role_values`, so re-executing from those alone must give
    `out_values`."""
    from datagen.generate import build_opcode_table
    rng = np.random.default_rng(3)
    alu = build_opcode_table({'R_ALU': 0.5, 'I_ALU': 0.5})   # no mem-op rows
    gen = collect_into_batches(
        generate_chunks(length_cap(3), rng, opcode_table=alu, chain_rate=0.5),
        batch_size=32,
        draw_anchors=lambda k: draw_anchor_states(rng, k * 4).reshape(k, 4, -1),
        max_chunk_len=3)
    b = next(gen)
    assert b.out_values.shape == (32, 4, 3)
    assert b.in_role_values.shape == (32, 4, 6) and b.in_roles.shape == (32, 6)
    assert not np.array_equal(b.in_role_values[0], b.in_role_values[1])
    for i in np.nonzero(b.out_regs_valid)[0]:
        toks, pos, chunk = b.tokens[i, :b.token_lens[i]].tolist(), 0, []
        while pos < len(toks):
            ins, pos = decode_instruction(toks, pos)
            chunk.append(ins)
        got = _reexecuted(chunk, b.out_slot_regs[i], b.in_roles[i],
                          b.in_role_values[i], 3)
        assert np.array_equal(got, b.out_values[i]), chunk


def test_eof_clean():
    assert RVT_FORMAT.read_batch(io.BytesIO(b''), Batch) is None


def test_pass_through_bytes():
    b = _sample_batch()
    buf = io.BytesIO()
    RVT_FORMAT.write_batch(buf, b)
    written = buf.getvalue()
    buf.seek(0)
    assert RVT_FORMAT.read_batch_bytes(buf) == written


def test_reader_concatenates():
    # No stream header: batches are self-describing, so writing them
    # back-to-back == cat-ing files; the reader yields all of them.
    rng = np.random.default_rng(0)
    anchors = draw_anchor_states(np.random.default_rng(0), 4)
    gen = collect_into_batches(
        generate_chunks(length_cap(2), rng),
        batch_size=8,
        draw_anchors=lambda k: draw_anchor_states(rng, k * 4).reshape(k, 4, -1),
        max_chunk_len=2,
    )
    b1, b2 = next(gen), next(gen)
    buf = io.BytesIO()
    RVT_FORMAT.write_batch(buf, b1)
    RVT_FORMAT.write_batch(buf, b2)
    buf.seek(0)
    assert len(list(RVT_FORMAT.reader(buf, Batch))) == 2


def test_round_trip_preserves_fields():
    """A packed batch survives write -> read with its fields intact (OB=0
    when no out_regs payload is supplied)."""
    chunks = [_instrs_to_chunk([Instruction('ADD', 1, 2, 3)])]
    b = _pack(chunks)
    buf = io.BytesIO()
    RVT_FORMAT.write_batch(buf, b)
    buf.seek(0)
    got = RVT_FORMAT.read_batch(buf, Batch)
    assert np.array_equal(got.tokens, b.tokens)
    assert got.valid.tolist() == b.valid.tolist()
    assert got.out_values.shape[0] == 0        # OB=0, no oracle supplied


def test_bad_magic_raises():
    b = _sample_batch()
    buf = io.BytesIO()
    RVT_FORMAT.write_batch(buf, b)
    bad = io.BytesIO(b'XXXX' + buf.getvalue()[4:])
    with pytest.raises(ValueError, match='Bad magic'):
        RVT_FORMAT.read_batch(bad, Batch)


# ---------------------------------------------------------------------------
# Wire-format failure modes — truncation and dtype corruption.
# Each batch is self-describing: prefix (4 magic + N dtype chars) then a
# uint32 dimension header then the raw body. There is no version field.
# ---------------------------------------------------------------------------

def _serialized_sample():
    b = _sample_batch()
    buf = io.BytesIO()
    RVT_FORMAT.write_batch(buf, b)
    return buf.getvalue()


def test_truncated_after_partial_prefix_raises():
    data = _serialized_sample()
    # A nonzero-but-short read of the prefix is a torn batch, not clean EOF.
    truncated = data[:RVT_FORMAT.batch_prefix_size - 1]
    with pytest.raises(EOFError, match='prefix'):
        RVT_FORMAT.read_batch(io.BytesIO(truncated), Batch)


def test_truncated_after_prefix_raises():
    data = _serialized_sample()
    # Full prefix present, header missing entirely → header read comes up short.
    truncated = data[:RVT_FORMAT.batch_prefix_size]
    with pytest.raises(EOFError, match='header'):
        RVT_FORMAT.read_batch(io.BytesIO(truncated), Batch)


def test_truncated_after_partial_header_raises():
    data = _serialized_sample()
    prefix_n = RVT_FORMAT.batch_prefix_size
    header_n = RVT_FORMAT.batch_header.size
    truncated = data[:prefix_n + header_n - 1]
    with pytest.raises(EOFError, match='header'):
        RVT_FORMAT.read_batch(io.BytesIO(truncated), Batch)


def test_truncated_after_partial_body_raises():
    data = _serialized_sample()
    prefix_n = RVT_FORMAT.batch_prefix_size
    header_n = RVT_FORMAT.batch_header.size
    # Prefix + header intact, body cut one byte short.
    truncated = data[:-1]
    assert len(truncated) > prefix_n + header_n
    with pytest.raises(EOFError, match='body'):
        RVT_FORMAT.read_batch(io.BytesIO(truncated), Batch)


def test_truncated_body_passthrough_raises():
    """read_batch_bytes (the cat/pass-through path) also rejects a torn body."""
    data = _serialized_sample()
    with pytest.raises(EOFError, match='body'):
        RVT_FORMAT.read_batch_bytes(io.BytesIO(data[:-1]))


def test_corrupt_dtype_signature_raises():
    data = bytearray(_serialized_sample())
    # Dtype-signature chars follow the 4-byte magic. A schema change shifts
    # this signature, so it (not a version field) is what rejects a
    # mismatched stream.
    sig_start = 4
    data[sig_start] ^= 0xFF
    with pytest.raises(ValueError, match='[Dd]type'):
        RVT_FORMAT.read_batch(io.BytesIO(bytes(data)), Batch)


# ---------------------------------------------------------------------------
# pack_batch overflow + payload-shape checks
# ---------------------------------------------------------------------------

def test_pack_rejects_too_many_chunks():
    chunks = [_instrs_to_chunk([Instruction('ADD', 1, 2, 3)]) for _ in range(3)]
    with pytest.raises(ValueError, match='exceeds target_B'):
        pack_batch(chunks, target_B=2,
                   target_max_tokens=4 * MAX_INSTR_TOKENS,
                   target_max_n_instrs=4)


def test_pack_rejects_token_overflow():
    chunks = [_instrs_to_chunk([Instruction('ADDI', 1, 0, 5),
                                Instruction('ADD', 2, 1, 1)])]
    # target_max_tokens=1 is smaller than this chunk's token count.
    with pytest.raises(ValueError, match='max_tokens'):
        pack_batch(chunks, target_B=1, target_max_tokens=1,
                   target_max_n_instrs=4)


def test_pack_rejects_instr_count_overflow():
    chunks = [_instrs_to_chunk([Instruction('ADD', 1, 2, 3),
                                Instruction('SUB', 4, 5, 6),
                                Instruction('XOR', 7, 8, 9)])]
    with pytest.raises(ValueError, match='max_n_instrs'):
        pack_batch(chunks, target_B=1,
                   target_max_tokens=8 * MAX_INSTR_TOKENS,
                   target_max_n_instrs=2)


def test_pack_rejects_aux_first_dim_mismatch():
    chunks = [_instrs_to_chunk([Instruction('ADD', 1, 2, 3)])]
    # AuxPayload sized for 2 rows but only 1 chunk.
    bad_aux = AuxPayload(
        live_in_mask=np.zeros((2, N_REGS), dtype=bool),
        live_out_mask=np.zeros((2, N_REGS), dtype=bool),
        pc_writes=np.zeros((2,), dtype=bool),
        in_slot_regs=np.full((2, 32), AUX_CE_IGNORE, dtype=np.int8),
        out_slot_regs=np.full((2, 16), AUX_CE_IGNORE, dtype=np.int8),
        out_inputs=np.full((2, 16, 32), AUX_CE_IGNORE, dtype=np.int8),
        precomputed=[None, None],
    )
    with pytest.raises(ValueError, match='aux_payload first dim'):
        pack_batch(chunks, target_B=1,
                   target_max_tokens=4 * MAX_INSTR_TOKENS,
                   target_max_n_instrs=4, aux_payload=bad_aux)


def test_peek_magic_accepts_and_does_not_consume():
    b = _sample_batch()
    buf = io.BytesIO()
    RVT_FORMAT.write_batch(buf, b)
    # peek_magic peeks, so wrap in a buffered (peekable) reader, as the real
    # tools' open(...,'rb')/stdin.buffer streams already are.
    f = io.BufferedReader(io.BytesIO(buf.getvalue()))
    RVT_FORMAT.peek_magic(f)              # accepts a valid stream, no raise
    assert RVT_FORMAT.read_batch(f, Batch) is not None  # did not consume


def test_peek_magic_rejects_bad_magic():
    bad = io.BufferedReader(io.BytesIO(b'XXXX' + b'\x00' * 64))
    with pytest.raises(ValueError, match='Bad magic'):
        RVT_FORMAT.peek_magic(bad)


def test_header_bounds_reject_garbage_dims():
    # A syntactically-valid header with an insane dimension is rejected on read
    # (structural validation), not trusted to size a gigantic body read.
    with pytest.raises(ValueError, match='Invalid rvt header'):
        RVT_FORMAT._check_header_bounds((0, 32, 1, 4, 0))      # B == 0
    with pytest.raises(ValueError, match='Invalid rvt header'):
        RVT_FORMAT._check_header_bounds((4, 32, 1, 300, 4))    # n_anchors > 256
    RVT_FORMAT._check_header_bounds((4, 32, 1, 4, 4))          # in-bounds: ok


# ---------------------------------------------------------------------------
# build_targets
# ---------------------------------------------------------------------------

def test_build_targets_aux_content_and_none_rows():
    """build_targets / _aux_from_precomputeds produce correct live masks +
    slot regs for a known instruction, and zero-mask / AUX_CE_IGNORE rows
    for chunks without a usable Precomputed (mem-op, invalid)."""
    anchors = draw_anchor_states(np.random.default_rng(0), 4)
    chunks = [
        _instrs_to_chunk([Instruction('ADD', 5, 1, 2)]),   # row 0: real aux
        _make_invalid_chunk([5, 6, 7]),                    # invalid → None row
        _instrs_to_chunk([Instruction('LW', 9, 0, 3)]),    # mem-op → None row
    ]
    aux, _ov, _oiv, orv = build_targets(chunks, draw_anchors=lambda k: np.broadcast_to(anchors, (k, *anchors.shape)), max_n_instrs=1)
    assert orv.tolist() == [True, False, False]

    # Row 0: ADD x5,x1,x2.
    assert np.nonzero(aux.live_in_mask[0])[0].tolist() == [1, 2]
    assert np.nonzero(aux.live_out_mask[0])[0].tolist() == [5]
    assert aux.in_slot_regs[0, 0] == 1
    assert aux.in_slot_regs[0, 1] == 2
    assert (aux.in_slot_regs[0, 2:] == AUX_CE_IGNORE).all()
    assert aux.out_slot_regs[0, 0] == 5
    assert (aux.out_slot_regs[0, 1:] == AUX_CE_IGNORE).all()
    assert not aux.pc_writes[0]

    # Rows 1 (invalid) and 2 (mem-op): zero masks, all-ignore slots.
    for r in (1, 2):
        assert not aux.live_in_mask[r].any()
        assert not aux.live_out_mask[r].any()
        assert (aux.in_slot_regs[r] == AUX_CE_IGNORE).all()
        assert (aux.out_slot_regs[r] == AUX_CE_IGNORE).all()


# ---------------------------------------------------------------------------
# Fixed-shape (allocator-fragmentation) invariant on collect_into_batches.
# Every batch from one configured generator MUST share an identical shape so
# PyTorch's caching allocator doesn't fragment over a long run.
# ---------------------------------------------------------------------------

def _drain(gen, n):
    return [next(gen) for _ in range(n)]


def test_fixed_shape_with_invalids():
    rng = np.random.default_rng(0)
    anchors = draw_anchor_states(np.random.default_rng(0), 4)
    invalid_rng = np.random.default_rng(99)

    def invalid_provider():
        # Variable-length bogus windows — would yield ragged shapes if the
        # padding-to-target guarantee weren't enforced.
        n = int(invalid_rng.integers(2, 6))
        return invalid_rng.integers(4, 20, size=n).tolist()

    gen = collect_into_batches(
        generate_chunks(length_cap(3), rng),
        batch_size=8,
        draw_anchors=lambda k: np.broadcast_to(anchors, (k, *anchors.shape)),
        invalid_rate=0.25, invalid_provider=invalid_provider,
        max_invalid_window=20, max_chunk_len=3)
    batches = _drain(gen, 5)

    shape0 = batches[0].tokens.shape
    ilen0 = batches[0].instr_lens.shape
    for b in batches:
        assert b.tokens.shape == shape0
        assert b.instr_lens.shape == ilen0

    # invalid_rate>0 must actually produce invalid (valid==False) rows that
    # are real invalid windows (token_len>0), not just padding rows.
    saw_invalid_window = False
    for b in batches:
        for i in range(b.tokens.shape[0]):
            if not b.valid[i] and b.token_lens[i] > 0:
                saw_invalid_window = True
    assert saw_invalid_window, 'invalid_rate>0 yielded no invalid windows'


def test_fixed_shape_single_rule_out_regs():
    """The `single` rule (T1) ships per-output values (OB==B) like every
    other rule (the T1/T2 unification), at a fixed batch shape."""
    rng = np.random.default_rng(1)
    anchors = draw_anchor_states(np.random.default_rng(0), 4)
    gen = collect_into_batches(
        generate_chunks(single(), rng),
        batch_size=8,
        draw_anchors=lambda k: np.broadcast_to(anchors, (k, *anchors.shape)),
        max_chunk_len=1)
    batches = _drain(gen, 5)

    shape0 = batches[0].tokens.shape
    ilen0 = batches[0].instr_lens.shape
    ov0, oiv0 = batches[0].out_values.shape, batches[0].in_role_values.shape
    for b in batches:
        assert b.tokens.shape == shape0
        assert b.instr_lens.shape == ilen0
        assert b.out_values.shape == ov0 and b.in_role_values.shape == oiv0
        assert b.out_values.shape[0] == b.tokens.shape[0]       # OB == B
    # out_regs carries meaningful rows.
    assert any(b.out_regs_valid.any() for b in batches)


def _decode_all(toks):
    pos, out = 0, []
    while pos < len(toks):
        ins, pos = decode_instruction(toks, pos)
        out.append(ins)
    return out


def test_generated_rows_carry_their_own_fresh_states():
    """The generator records each row's behaviour-anchor fields at fresh
    states of its own, never the shared witness states, and draws them from a
    stream separate from the chunks'."""
    import types
    from datagen.__main__ import _build_batches_iter
    from datagen.compare import witness_states
    cfg = types.SimpleNamespace(rule='cap=2', heldout_anchors=False, n_states=8,
                                config='configs/instr_alu_writers_chain010_degen025_aim050.json',
                                batch_size=16, max_invalid_window=32)
    b = next(_build_batches_iter(cfg, 3))
    rows = [r for r in range(16) if b.out_regs_valid[r]]
    assert len({b.fr_in[r].tobytes() for r in rows}) == len(rows)
    w = witness_states()[:, 1:b.fr_in.shape[1] + 1].T
    assert not any(np.array_equal(b.fr_in[r], w) for r in rows)


def test_each_training_batch_draws_its_own_shared_witness_states():
    """Every row of a training batch is recorded at one set of witness
    states, and the set changes from batch to batch, so the distance target's
    steps move; a scoring corpus keeps the fixed set. A row that writes only
    a register it does not read leaves every position at its placed value,
    so all such rows of a batch show the same columns."""
    import types
    from datagen.__main__ import _build_batches_iter
    from datagen.compare import witness_states
    cfg = types.SimpleNamespace(rule='single', heldout_anchors=False, n_states=8,
                                config='configs/instr_alu_writers_degen025_aim050.json',
                                batch_size=64, max_invalid_window=32)

    def placed(b):
        rows = [r for r in range(b.rf_pos.shape[0]) if b.out_regs_valid[r] and b.n_wo[r] == 1]
        assert len(rows) > 1
        cols = {b.rf_pos[r, 0].tobytes() for r in rows}
        assert len(cols) == 1          # one witness set across the batch
        return cols.pop()

    it = _build_batches_iter(cfg, 4)
    first, second = placed(next(it)), placed(next(it))
    fixed = np.ascontiguousarray(witness_states()[:, 1:3].T).astype(np.int32).tobytes()
    assert first != second and fixed not in (first, second)
    held = _build_batches_iter(types.SimpleNamespace(**{**vars(cfg), 'heldout_anchors': True}), 4)
    assert placed(next(held)) == fixed


def test_each_row_ships_its_neighbours_at_its_own_states():
    """With a neighbour count, every row ships that many neighbours, each
    recorded at the row's own anchor states (executing a neighbour on the
    row's fr_in reproduces its fr_change) with its distance target from the
    row; the corpus's own rows are those of the same config without
    neighbours."""
    import types
    from datagen.__main__ import _build_batches_iter
    from datagen.compare import precompute_chunk, N_FRESH
    from datagen.generate import neighbour_edits
    cfg = types.SimpleNamespace(rule='cap=2', heldout_anchors=False, n_states=8,
                                config='configs/instr_alu_writers_chain010_degen025_aim050_nb16.json',
                                batch_size=8, max_invalid_window=32)
    plain = types.SimpleNamespace(**{**vars(cfg),
                                     'config': 'configs/instr_alu_writers_chain010_degen025_aim050.json'})
    b, p = next(_build_batches_iter(cfg, 3)), next(_build_batches_iter(plain, 3))
    assert b.nb_valid.shape == (8, 16) and b.nb_valid.all()
    assert np.array_equal(b.tokens, p.tokens)
    assert ((b.nb_target >= 0) & (b.nb_target < 1)).all()
    # Rebuild row 0's neighbours from the same stream and check one record.
    row = _decode_all(b.tokens[0, :b.token_lens[0]].tolist())
    nbs = neighbour_edits(row, np.random.default_rng([3, 3]), 16)
    own = np.zeros((N_FRESH, 32), dtype=np.int32)
    own[:, 1:b.fr_in.shape[1] + 1] = b.fr_in[0].T
    q = precompute_chunk(nbs[0], draw_anchor_states(np.random.default_rng(0), 8), 2,
                         own_states=(own, b.fr_weight[0]), canonical_only=True)
    assert np.array_equal(q.fr_change, b.nb_fr_change[0, 0])
