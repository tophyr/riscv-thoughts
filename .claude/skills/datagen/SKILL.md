---
name: datagen
description: >
  Reference for the RVT data-generation pipeline — the datagen/ package (the
  `python -m datagen` generator tool) and the multinode wrappers
  (multinode_gen.sh, scripts/multinode_remote.sh). Load this BEFORE
  generating a corpus, editing datagen/ or any pipeline script, changing the RVT
  format, debugging worker/throughput/OOM issues, or wiring gen→train. Copy its
  canonical commands rather than improvising one from memory.
---

# RVT data-generation pipeline

The pipeline turns a random RV32I instruction stream into binary training
batches consumed over stdin by the trainers. One generator, one format.

```
python -m datagen     fork one worker per core → each: instrs → chunks → targets
                      → packed Batch; interleave all workers (+ external RVT
                      inputs) → stdout (RVT bytes). --count N bounds the run;
                      -v reports throughput.
train_encoder.py      T1 trainer (reads RVT on stdin)
train_t2_encoder.py   T2 trainer (reads RVT on stdin, needs a frozen T1)
```

## Terms

- **thor** is the training machine (the GPU); **odin** is a second machine
  that runs generator workers and streams their batches to thor.
- A **worker** is one generator process; a **pool** is the set a `datagen`
  invocation forks. To **mux** is to interleave several batch streams into
  one.
- A **corpus** is the training-data distribution a config file defines
  (Configs, below), or a stored file of its batches. A **cell** is one
  training configuration — a corpus plus the trainer's flags; an **arm** is one
  cell of a comparison.
- **Anchor states** are what RISCV_DESIGN calls input states: the starting
  register values a chunk is run at for its value-prediction targets.
  **Witness states** are the 64 shared states the distance is measured at.
- The **writers**, **degenerate**, **chain**, **aim** and **neighbours** parts
  of a corpus are defined under Configs.

The generator and trainers are UNIX filters over the **RVT binary stream**;
they talk only through that stream. `print()` inside the generator is redirected
to stderr (`binary_stdout()`, `datagen/__main__.py`) so stdout stays pure data.
Bounding the batch count (`--count`) and measuring throughput (`-v`) are
`datagen`'s own flags; there is no separate corpus tooling.

## `datagen` is parallel by default — there is no single-worker mode.

Generation+analysis (SSA, anchor execution, value-prediction precompute)
is CPU-bound and one worker pins one core. The GPU is far faster than one
core can supply, so a single-core generator silently starves the trainer and
idles the GPU.

**The per-chunk records are Rust** (`datagen/native`, a PyO3 module
`datagen_native`): `precompute_chunk`'s structural analysis (reads, colours,
canonical roles, executions) and its distance and anchor records, and a row's
neighbours' records with their pair targets in one call
(`_neighbour_records`). `datagen.compare.native()` uses it whenever it is
importable; `DATAGEN_NATIVE=0` selects the Python implementation, which stays
as its reference. The two build identical batches, every field byte for byte
(`datagen/tests/test_native.py`, which skips when the module is not built).
Build it into the venv after any change under `datagen/native/`, and before
generating locally — a stale build runs silently:
`(cd datagen/native && ../../.venv/bin/python -m maturin develop --release)`.
`multinode_gen.sh` builds it on every launch and ships the module to odin,
which has the same Python and glibc. Rust's `ln_1p` is libm's, and numpy's
`log1p` can differ from libm in the last bit on an AVX-512 machine, so the
test compares float fields to a relative 1e-6; on thor and odin every field
matches exactly.

`datagen` therefore spawns **one worker per CPU core by default** (override
with `--gen-count N`), forked as an INTERNAL function with no CLI of its own:
you *cannot* run a lone worker by hand, by design. Generation is **infinite** by
default — bound the run with `--count N` (emit N batches then stop & reap), or
let the trainer close the pipe. Still confirm the GPU is the bottleneck: run
with `-v` to print windowed throughput (batch/s, MB/s) — if that rate sits above
the trainer's step rate the GPU is the bottleneck; if it tracks the trainer you
are core-bound (add cores / mux in more).

To mux an external RVT stream alongside the live workers, pass it as a
positional input — a file, a process substitution, or a piped/redirected stdin
(all auto-detected): `python -m datagen 8:<(nc host port) --rule …`, or simply
`cat corpus.rvt | python -m datagen --rule …`. A tty or `/dev/null` on stdin is
skipped, so bare generation (and a generator run with `</dev/null` in a script)
is unaffected. (To replay a pure corpus with no generation: `cat corpus.rvt |
python -m datagen --gen-count 0`.)

## Canonical commands — this file is their only copy; copy these, don't improvise

`datagen` defaults to all cores; bound the run with `--count N`.
Generation flags are first-class — there is no `--` separator.

Two cells are the whole catalogue: the T2 cell below ("Current T2 config") and
the T1 cell after it ("T1 config"). Both generate on odin's pool with no local
workers — front the trainer with `multinode_gen.sh` (see "Multinode /
remote generation"), which takes the generation flags as env vars, with the
same `| trainer` tail. `--count N`
emits exactly N batches, then closes stdout and reaps the whole worker pool.

`--n-steps` only shapes the cosine-LR schedule and the ETA display — it is NOT a
hard step cap. Training runs until stdin EOF (`add_common_train_args`,
`scripts/_common.py`). Bound the batch count with `datagen --count N`
(`datagen` has no per-worker `-n`).

**Current T2 config.** The encoder has no
settings to pass: register slots are seeded from their structural colour in
the chunk's dataflow graph, the pool reads the written slots only, and value
prediction reads the essence, at every tier (RISCV_DESIGN, "Value prediction").

```bash
RULE="cap=$LEN" BATCH_SIZE=128 REMOTE_GEN=96 LOCAL_GEN=0 \
  CONFIG=configs/instr_alu_writers_chain010_degen025_aim050_nb16.json ./multinode_gen.sh "$STEPS" \
  | python scripts/train_t2_encoder.py --t1-model runs/t1_anchor_nb16_s256_b128/encoder.pt \
    --d-out 512 --d-event 16 --op-cell-depth 4 --vp-head-depth 12 \
    --n-pool-heads 16 --route binding --distance-weight 1.0 --anchor-weight 1.0 \
    --n-steps "$STEPS" --lr 1.73e-4 --warmup-steps 30000 --out-dir "$OUT"
```

T2 trains at `LEN=2`, `STEPS=3000000` on its training corpus (Configs,
below: ALU instructions that write a register, one chunk in ten chained,
degenerate operands and chunk shapes, aimed anchor states, and 16 neighbours
per row that only the behaviour anchor sees), with the behavioral distance term on
Φ and the behaviour anchor (EXPERIMENT_LOG, "The behaviour anchor", finding
80), and a twelve-layer vp head (every vp head is a residual stack with
LayerNorm; a plain Linear+ReLU stack cannot evaluate a composed chunk exactly
even from a perfect description, EXPERIMENT_LOG, "T2 faithfulness", finding
34). The chain rate is necessary for the composed slots (finding 30). The
cell takes 15 ms/step on the GPU and peaks at about 4 GiB; about half the
step is the behaviour anchor Φ, whose relational layer is a fused Triton kernel
(`compressor/phi_kernel.py`) that never writes its per-(state, output,
input) pairs to memory. Odin's 96 workers alone keep it there, with the
GPU about 97% busy; the pool supplies about 75 batches/s in steady
state against the 66 the step draws; local workers beside the trainer slow it, by
taking the CPU its per-step host work needs (26–28 ms/step with 24). Cells are
compared at equal rows seen: 3M steps at 128 rows is the 1M-step schedule at
384 rows that the register-frame cells were judged at (finding 39), and the learning rate and warmup are
scaled with the batch from 3·10⁻⁴ and 10k. Value prediction still improves
far past that (a T2 fails about four times as many held-out triples at 1M
steps of 384 as at 3M; EXPERIMENT_LOG, "The register frame", findings 60
and 61). It is graded on the unmodified
`instr_alu_writers.json`, the population the model will actually meet.

**A batch is 128 distinct chunks, each with 16 neighbours.** Every row is its
own chunk at its own anchor draw. The encoder is exactly rename-equivariant
and the inputs of the value-prediction head are ordered by canonical role,
never by register number, so a register-relabelled copy of a row would
contribute the same loss and gradient as the row itself (EXPERIMENT_LOG,
"The register frame", finding 40); the
generator therefore makes none. Its neighbours — one operand of one
instruction changed (`neighbour_edits`) — are not rows: they ship only what
Φ reads (`nb_*`, recorded at the row's own anchor states) and a distance
target from the row, computed in the generator (`pair_distance`).

`--d-out 512` is the register-state width, and 512 is where it stays: 256 → 512
is a real gain and 512 → 1024 buys nothing at any training budget measured, at
2.6x the step time (EXPERIMENT_LOG, "T2 faithfulness", finding 17).

`scripts/run_t2.sh` runs exactly this cell with each knob as an env var
(`DOUT`, `LEN`, `STEPS`, `BATCH`, `LR`, `WARMUP`, `NPOOL`, `DIST`, …, `T1` for
the frozen lower tier, `CONFIG` for the corpus, `GEN` for the local generator
workers), names the run
directory after them, records the corpus, and scores the result: vp at held-out
anchors, and the emitted binding exact per chunk. The directory ends in the
config's name with the `instr_` prefix dropped
(`…_dist1.0_anchor1.0_alu_writers`), so two corpus arms of one configuration
cannot collide; `TAG=<name>` additionally suffixes it so a re-run of an
already-recorded cell does not overwrite it, and the script refuses to start
a cell whose directory already holds a `t2.pt`. It generates on odin through
`multinode_gen.sh` (`REMOTE_GEN`, default 96; `LOCAL_GEN` local workers beside
it; `PORT` the link); with `REMOTE_GEN=` empty it runs `GEN` local workers
instead. Before training it
writes `code.patch` (the tree's diff against HEAD) and `code_untracked.tgz`
into the run directory, so a run can be scored or resumed after the tree
moves on: a scorer that loads a checkpoint into a later tree fails at load
when the model's parameters changed in between.
Prefer it to typing the pipeline by hand — but **never edit it while a copy is
running**: bash reads a script incrementally, so an edit shifts the file offsets
under the running shell. The symptoms are a spurious `syntax error near 'fi'`,
or the eval-corpus block's redirect running outside its `if` and truncating the
shared eval corpus (`runs/eval/t2_heldout64_len2.rvt`) to 0 bytes, which shows
as `binding: … rows=0` in every eval afterwards. Wait for the sweep, or edit a
copy.

**A replicate needs `GEN_SEED`.** Both generator pools default to `--seed 0`, so
re-running a cell otherwise redraws the same instruction stream and measures
only initialization variance. `GEN_SEED=7 … TAG=s7 bash scripts/run_t2.sh` draws
a different corpus from the same distribution, anchor states included.
Replicating is not optional for a sweep — see METRICS.md on null interventions.

**A run's `t2.pt` appears long before the run ends**, because the trainer
checkpoints every `--save-every` steps (default 10000; a save stalls the GPU,
so it is kept off the 100-step log cadence). Wait on the trainer process
exiting, or on `run_t2.sh` logging `final:`; scoring the file as soon as it
exists reads a partial model.

**Scoring a run at a stated budget.** A run directory keeps only its latest
`t2.pt`, and `run_t2.sh` scores only at the end. To score at a given number of
rows seen, copy `t2.pt` and `hparams.json` aside when the log passes that step
(or stop the run there) and run `probes/frame_scorecard.py`,
`probes/novel_equivalences.py` and `probes/partner_chunks.py` on the copy.
`run_t2.sh` calls a bare `python`, so activate `.venv` before it.

**Resuming a run.** `--resume <run_dir>` restores the weights, optimizer,
learning-rate schedule and step from its `train_state.pt`; `run_t2.sh` cannot
resume, so type the pipeline by hand. Give the generator a new `GEN_SEED`, or
the resumed run redraws the batches it has already trained on, and record the
seed in the run directory.

**T1 config.** T1 and T2 run the same core at the same settings, so the
command below differs from the T2 cell only in its ingestion front-end and its
hparams. Its corpus is the writers corpus with a quarter of instructions
given a degenerate operand, half of every row's anchor states aimed where its
output changes, and 16 Φ-only neighbours per row; collapse comes from the behaviour anchor (`--anchor-weight`; EXPERIMENT_LOG,
"The behaviour anchor", findings 64 and 80). The frozen T1 is
`runs/t1_anchor_nb16_s256_b128`; earlier T1s do not load into the current
core, whose Φ is 64 wide. Its vp head has three hidden layers (the trainer's
default) of the residual-with-LayerNorm form every vp head takes, the
smallest depth with which T1 reaches exact vp at held-out anchors, and that
takes the 500k-step schedule at 384 rows (EXPERIMENT_LOG, "T2 faithfulness",
finding 33), here 1.5M steps at 128. It runs at 6 ms/step with 96 workers on
odin and none local, about 2½ h, with the GPU about 85% busy; the pool
supplies about 175 batches/s against the 167 the step draws.

```bash
RULE=single BATCH_SIZE=128 REMOTE_GEN=96 LOCAL_GEN=0 \
  CONFIG=configs/instr_alu_writers_degen025_aim050_nb16.json ./multinode_gen.sh 1500000 \
  | python scripts/train_encoder.py --d-model 128 --n-heads 4 --n-layers 2 \
    --d-out 64 --max-window 32 --vp-head-depth 3 --distance-weight 1.0 \
    --anchor-weight 1.0 --n-steps 1500000 --lr 1.73e-4 --out-dir "$OUT"
```

`--out-dir` names a directory under `runs/`: the trainers prepend `runs/`, so
passing `runs/<name>` writes to `runs/runs/<name>`.

datagen ships each row's register file after the chunk at 64 shared witness
states, under every placement of its canonical inputs (`rf_pos`, `rf_wo`),
and the trainer builds the B×B distance target from them before each step,
as two fused kernels replayed as one CUDA graph of its own
(`GraphedDistanceTargets`, `compressor/train.py`). Both trainers take
`--distance-weight` (default 0, off); between two chunks the target is
tanh of the root-sum-square of their per-register distances, minimised over
the second row's placements (`register_distance_targets`; RISCV_DESIGN,
"Collapse"). With the anchor on, the term grades Φ's points, the row pairs
and each row's neighbours averaged apart; with it off, the essence.

Both trainers expose the same model hparams — `--d-event`, `--op-cell-depth`,
`--vp-head-depth`, `--n-pool-heads` — since T1 and T2 run the same core
(`scripts/train_encoder.py`, `scripts/train_t2_encoder.py`). Those are
dimensions; the core's behaviour is not configurable from either trainer, so
there is no way to run the two tiers on different versions of it.

**A checkpoint loads only into the exact module layout it was saved from.**
`load_frozen_encoder` and `load_t2` (`scripts/_common.py`) call a strict
`load_state_dict` with no remapping, and the core has one module layout, so a
checkpoint whose parameters differ from it in any name or shape — one lacking
the behaviour anchor (`anchor.*`) or carrying one of another width, say —
fails at load. A change to the core's parameters therefore needs a check
against the frozen T1 checkpoint, not just the test suite (CLAUDE.md, "A
refactor or vectorization keeps the math").

## INVARIANTS

The seven invariants that silently corrupt data or training when violated live in
**CLAUDE.md** ("Data generation pipeline"), which is always loaded — you cannot
opt into a warning you do not know you need. They are kept in one place, there;
do not restate them here.

## datagen reference

`--rule` grammar (`_parse_rule`, `datagen/__main__.py`; rule constructors
`single` … `either`, `datagen/generate.py`). Default `--rule` is `branch+cap=8`:
- `single` — one instruction per chunk (T1). `max_len=1`. Ships the
  per-output value targets like every other rule.
- `cap=N` — fixed length N.
- `branch+cap=N` — terminate at a branch OR length N.
- `transform+cap=N` — terminate at a memory-op / branch / jump OR length N.
- Components join with `+` and compose via `either()` (terminate when ANY fires).
- **A bare `branch` or `transform` (no `cap=`) is rejected eagerly** — it can
  build an unbounded chunk. Error says "unbounded … Add a cap". Validated in
  the PARENT before forking (`main` in `datagen/__main__.py` calls
  `_parse_rule`) and again in `collect_groups` via `rule.max_len is None`
  (`datagen/generate.py`).

Generation flags (per worker, first-class — NO `--` separator; defaults in
parens, from the argparse groups in `datagen/__main__.py`): `--rule`
(`branch+cap=8`), `--batch-size B` (384 — rows per batch, one chunk each),
`--n-states` (8 — anchor states per row, drawn per chunk and shipped in the
batch), `--heldout-anchors` (off — execute every row at the fixed held-out
set instead; for scoring corpora only), `--max-invalid-window`
(32 — the token-length cap on an injected invalid window), `--config PATH`
(unset → the built-in `DEFAULT_DISTRIBUTION`), `--seed` (0; worker i
gets seed+i). **A corpus's composition is settable only in the config file**:
the opcode mix, `exclude_x0_dest`, and the `invalidity` / `chain` /
`degenerate` / `aim` blocks have no CLI override, so the file a run names
describes the corpus completely. There is **no `--n-batches`** — generation is
infinite; bound the total with `--count N`.

Pool / mux flags: `--gen-count N` (default = all CPU cores; `0` = pure mux of the
external inputs), `--gen-weight`, positional `inputs` (`path` or `WEIGHT:path`,
files or pipes), `--mode` (`fifo` as-ready default / `round-robin` / `weighted`,
auto-selected if any `W:path` weight ≠ 1.0; weights bias ORDER not count),
`--shuffle-seed`, `--worker-log-every N` (per-worker stderr heartbeat; 0 =
start/end only — workers are noisy at scale). A piped/redirected **stdin** (FIFO
or regular file — not a tty or `/dev/null`) is auto-added as an input at weight
1.0; it's read lazily through a private dup of fd 0 (so an early `--count` exit
can't deadlock interpreter shutdown on `sys.stdin`'s buffer lock).

Output flags (both hook the single `_Writer` chokepoint): `--count N` — emit
exactly N batches total (workers + muxed inputs) then stop and reap; `-v` —
windowed throughput (batch/s, MB/s) every `--log-every-sec` (default 5) plus a
final summary.

**A malformed batch from ANY source is fatal** (`_InputParseError`): datagen
prints `FATAL — malformed batch from <source>: …`, reaps the whole worker pool
(`killpg`), and exits non-zero — fail early, fail loud, never train on a
silently-truncated corpus. A CLEAN end-of-stream is not
malformed; it just drains that source (`read_batch_bytes` → None). (Normal `--count` shutdown stops reading
at the cap, so it never trips on a truncated tail — including the multinode nc
stream cut by the BrokenPipe cascade.)

### Workers cannot orphan — PR_SET_PDEATHSIG
Workers are forked `multiprocessing.Process` children that arm
`PR_SET_PDEATHSIG(SIGKILL)` as their first act (`_arm_pdeathsig`,
`datagen/__main__.py`), so the kernel SIGKILLs each worker the instant the
parent dies — **even on `kill -9` of the parent**. All workers share one
process group reaped via `killpg` on normal/BrokenPipe exit (`WorkerPool.reap`).
The regression test `test_no_orphan_workers_after_kill`
(`scripts/tests/test_pipeline.py`) SIGKILLs the parent and asserts zero
survivors.

No manual cleanup is needed after killing a `datagen`/multinode pipeline. If
you suspect a straggler anyway, list it with `pgrep -P <datagen_pid>` (workers
are fork children sharing the parent's argv, so identify them by parentage, not
by cmdline).

## RVT binary format (datagen/batch.py)

- **No version field.** There is exactly one RVT format; any change to it is
  immediate and global (no long-lived disk corpora, no out-of-sync remote
  generators), so there is no compatibility to negotiate and no legacy read
  path. Do not add a version field. The only per-batch schema check is magic +
  **dtype signature** (`BinaryFormat`'s prefix read): a body-field change shifts
  the signature and readers raise `Dtype mismatch`.
- **No stream header — every batch is self-describing** (4-byte magic `RVT\x00` +
  dtype signature, then an 8-uint32 dimension header, then a uint64 length
  and the body: its fields' bytes concatenated, byte-shuffled as 4-byte
  words and zstd-compressed; `BinaryFormat`'s docstring). This is the
  load-bearing property: **RVT streams concatenate with `cat`.**
  - Combine corpora: `cat a.rvt b.rvt > both.rvt`
  - **Second epoch = `cat corpus.rvt corpus.rvt | trainer`.** There is no built-in
    repeat; epochs are shell-level `cat`.
- Header fields: `B, max_tokens, max_n_instrs, n_anchors, OB, n_places,
  n_positions, n_neighbours`
  (`RVT_FORMAT`, `datagen/batch.py`). `OB` is the value-target row count —
  `B` in practice, always, since `build_targets` returns one row per row; the
  format still permits 0. A batch carries only what value prediction reads of
  each row's execution: per output slot at each anchor, the output's value
  (`out_values`, `OB, n_anchors, max_n_instrs`), and the chunk's input
  registers in canonical role order (`in_roles`, `B, n_positions`) with their
  values at each anchor (`in_role_values`, `OB, n_anchors, n_positions`). The trainer feeds those to the
  vp head (INVARIANT 1); the 32-register files a row executes from never leave
  the generator. The behavioral distance's fields: a row of a
  K-instruction corpus has its canonical inputs (`datagen/roles.py`) placed on
  `n_positions = 2K` register positions, under each of `n_places`
  placements — every permutation up to 4 positions (24 at K = 2), only the
  canonical one beyond — at the 64 shared witness states. `rf_pos` (`B,
  n_places, n_positions, 64`) is the final value on each position (the new
  value of a register the chunk wrote, the placed value otherwise); `rf_wo`
  (`B, n_places, max_n_instrs, 64`) the final value of each register written
  but not read, `n_wo` (`B`) how many; `rf_pos_zero/one`, `rf_wo_zero/one`
  the bits each column never changes across the 1,024-state bound family;
  `rf_wo_free` (`B, max_n_instrs`) each written-only register's squared
  distance from its old value. The behavioral distance is built from these
  (INVARIANT 7). The behaviour anchor's fields, at each row's own
  `N_FRESH` = 256 anchor states at the canonical placement: `fr_in` (`B,
  n_positions, 256`) the value placed on each position, `fr_change` its XOR
  with the final value, `fr_wo` (`B, max_n_instrs, 256`) the written-only
  registers, `fr_weight` (`B, 256`) each state's importance weight. Each
  row's `n_neighbours` neighbours ship `nb_fr_change`, `nb_fr_wo`, `nb_n_wo`
  (recorded at the row's own states, so they share its `fr_in` and
  `fr_weight`), `nb_target` (`B, n_neighbours`, the distance from the row) and
  `nb_valid`. Body field list +
  dtypes are the `BodyField(...)` list in `RVT_FORMAT`; the per-field header
  sanity bounds are its `header_bounds={...}`, enforced on every read by
  `BinaryFormat._check_header_bounds`.
- Per-instruction segmentation is NOT preserved on the wire — renaming and
  every target are computed at generation time, while the
  `list[Instruction]` is still in hand.

## Configs (configs/*.json)

**A config file IS a corpus definition, and nothing outside it can change
one.** It carries the opcode-category mix (weights must sum to 1.0) plus the
optional `invalidity`, `chain`, `degenerate`, `aim`, `neighbours` and `exclude_x0_dest` keys,
and no CLI flag or env var overrides any of them. So a sweep over corpus
composition is a file per arm — each arm reviewable in a diff, and each run
able to record what it was trained on (see "What a run records about its
corpus"). Validation: `validate_distribution` (`datagen/generate.py`); the
accepted non-opcode keys are `_CONFIG_EXTRA_KEYS` and an unknown key is a hard
error.

Seven configs exist. Add one when a run needs a corpus none of them describes,
and delete it once nothing runs it — an unused config is a corpus nobody can
attribute a result to.

- `instr_alu_writers.json` — **the corpus every model is scored on** (the
  held-out corpora under `runs/eval/` are drawn from it): ALU instructions
  only, register-register and register-immediate (0.55 / 0.45), with
  `exclude_x0_dest: true`. No invalidity, degenerate,
  chain or aim → a clean, all-valid, always-register-writing corpus. Every
  chunk is pure ALU, so `cap=N` and `branch+cap=N` behave identically here and
  the scripts use plain `cap=N`.
- `instr_alu_writers_degen025_aim050.json` — T1's corpus without
  neighbours, which the tests compare the neighbour corpus against. The
  writers corpus plus two blocks. `degenerate: {rate: 0.25}`: a quarter of
  instructions get one degenerate operand — an immediate of 0 or ±1, a shift
  of 0, 1 or 31, an x0 source, an operand read twice, or the destination made
  a source (`datagen.generate.degenerate_operands`) — as unpaired rows: the
  spellings where equivalences live, which a uniform draw rarely makes and
  the behaviour anchor can only place once training shows them (finding 64).
  `aim: {fraction: 0.5}`: half of every row's anchor states are rewritten in
  pairs to straddle the inputs where the row's output changes
  (`datagen/aim.py`); without it the distance term's T1 fails comparisons
  near their immediate (finding 42). A scoring corpus (`--heldout-anchors`)
  is never aimed.
- `instr_alu_writers_chain010_degen025_aim050.json` — T2's corpus without
  neighbours (finding 67's training corpus). The T1 corpus's two blocks plus `chain: {rate:
  0.10}`: a uniform register draw leaves only ~4.7% of two-instruction chunks
  with the second reading the first's result, and that scarcity — not any
  architectural limit — is what held down value prediction on outputs computed
  from the other instruction's result
  (EXPERIMENT_LOG, "T2 faithfulness", finding 30). `chain.rate` rewrites that
  fraction of chunks so each instruction reads its predecessor's result,
  leaving every opcode untouched (4.8% of `cap=2` rows composed at rate 0,
  15.4% at 0.10). On chunks the degenerate block also ties a quarter of them,
  after chaining, by one later instruction taking an earlier one's opcode,
  overwriting its register or taking a related immediate
  (`datagen.generate.degenerate_chunk`): the fold and cancellation shapes,
  3.5% of chunks against 0.5% without it (finding 66).
- `instr_alu_writers_degen025_aim050_nb16.json` and
  `instr_alu_writers_chain010_degen025_aim050_nb16.json` — **T1's and T2's
  training corpora** (finding 80): the two above plus `neighbours: {count:
  16}`, 16 near copies of each row that only the behaviour anchor sees
  (`datagen.generate.neighbour_edits`). A quarter change a source register;
  the rest move an immediate by a magnitude stratified over the octaves of
  1..2047, a quarter of those exact powers of two; a comparison's threshold
  is never moved. A chunk with no movable immediate gets only register edits.
- `instr_alu_writers_chain010_degen025_aim050_nb16_imm080_repeat060.json` —
  T2's training corpus made dense in independent immediate-instruction pairs,
  the corpus of the 1M-step fine-tune from the 3M T2 (EXPERIMENT_LOG, "The
  behaviour anchor", findings 84 and 85): immediate instructions at
  0.8 of the opcode mix, and `repeat: {rate: 0.6}`, which gives that fraction
  of chunks a later instruction with an earlier one's opcode when the two
  share a format, keeping its registers and immediate
  (`datagen.generate.repeat_group`). Two independent instructions of one
  opcode tie on every structural colour, so only their constants tell their
  results apart; a uniform draw makes 2.2% of chunks such an immediate pair,
  this corpus 17.4%. Register-register pairs fall to 3.3% of chunks.
- `instr_alu_writers_chain100.json` — **a scoring corpus for composed slots,
  never trained on.** The writers corpus at `chain.rate` 1.0, so every
  two-instruction chunk's second instruction reads the first's result. A
  natural held-out corpus holds ~2k composed chunks per 300 batches, too few to
  resolve a near-exact readout's residual; this one holds 128 per batch.
  Generate it when needed (~5 s), at the held-out anchors and an instruction
  seed no training pool uses:
  ```bash
  python -m datagen --rule cap=2 --batch-size 384 --n-states 64 \
      --heldout-anchors --config configs/instr_alu_writers_chain100.json \
      --seed 1000 --count 2000 --gen-count 16 > /tmp/h64_chain100_$$.rvt
  ```

`exclude_x0_dest: true` narrows the destination register to x1..x31
(`dest_regs` in `datagen/__main__.py`, consumed by `_make_instruction` in
`datagen/generate.py`), so every generated instruction actually writes a
register — no writes to x0. It does NOT touch the source registers: they
still draw from x0..x31 (`_SRC_REGS`, `datagen/generate.py`), so x0-as-operand
still occurs.

Invalid-window types (`datagen/invalidity.py`): `partial` (sub-slice of one
instr), `spanning` (crosses an instr boundary mis-aligned), `multi` (2–3 whole
instrs concatenated), `bogus` (random vocab tokens). The encoder learns to map
these near the origin (low magnitude); valid windows sit near the unit sphere.
A corpus with no `invalidity` block injects none, which is what makes the
writers corpora clean.

## What a run records about its corpus

A run directory carries `hparams.json` — `vars(args)` of the TRAINER, which
never sees the generator — so the model is recorded and the data is not.
`scripts/record_corpus.py` writes the other half as `corpus.json`:

```bash
python scripts/record_corpus.py runs/<dir> --config configs/<corpus>.json \
    --rule cap=2 --batch-size 128 --n-states 8 \
    --gen-seed 0 --count 3000000
```

It copies the config's CONTENTS, not its path, so editing that file afterwards
cannot change what the run claims to have trained on, and it records the knobs
that live outside the config — rule, batch size, anchors per row,
instruction-stream seed, batch count. `run_t2.sh` calls it before the pipeline
starts, so a run killed mid-training is still identified. A pipeline typed by
hand should call it too; a run without a `corpus.json` can only be attributed
by its directory name.


## Multinode / remote generation

- **`multinode_gen.sh TOTAL_BATCHES`** — the front-end for a training run whose
  generation outruns the local cores. Ships datagen sources to `odin` over ssh
  (tar stream), runs a remote `datagen` pool that streams RVT back over `nc`
  (`PORT`, default 6464), and muxes it with a local `datagen` pool. Output to
  stdout/file or piped to a trainer. Both pools generate infinitely; the local
  side bounds the joined stream to exactly `TOTAL_BATCHES` with `--count`, and
  on reaching it the BrokenPipe cascade (local→nc→remote) reaps every worker.
  `REMOTE=chrissarbora@odin`. Worker split is `REMOTE_GEN` (default 96) /
  `LOCAL_GEN` (default **0**): local datagen contends with a local GPU
  trainer's per-step host work, so the default offloads EVERY worker to odin;
  bump `LOCAL_GEN>0` only when writing a corpus to disk with no local trainer.
  At 96 workers, in steady state (after a few minutes' warm-up, which reads
  low), odin's pool supplies about 175 T1 or 75 T2 batches/s with every core
  busy (load average 96) and the link near its ceiling. Judge saturation by GPU utilisation sampled finer than the
  step-log cadence — `nvidia-smi --query-gpu=utilization.gpu --format=csv
  -lms 100` — because a stall at every log line beats against a 1 s sampler
  and reads as an occasional dip; use ms/step against the same config's figure
  as a floor check, and re-measure both whenever the cell's configuration
  changes — a figure from one configuration says nothing about another.

  **A batch is about 0.57 MB at len=1 and 1.28 MB at len=2 on the wire**, 128
  rows with 16 neighbours each at 8 anchor states (7.4 and 19 MB raw). The
  link is gigabit, a hard limit at about 100 MB/s of RVT, and the trainers
  draw about 95 MB/s at T1 (6 ms/step) and 85 MB/s at T2 (15 ms/step). Bytes per batch
  decide how fast a step the link can feed: the shuffle and zstd's 16 MiB
  window (which lets a neighbour's record match its row's) make a batch 27%
  (len=1) and 39% (len=2) smaller than zlib alone does. The neighbours' written-only values
  (`nb_fr_wo`) and the rows' anchor states (`fr_in`, random and nearly
  incompressible) are most of what is left. One core generates a len-2 batch in about 0.4 s and a len-1 batch in
  about 0.2 s on odin, so both tiers generate there with no local workers, as
  `scripts/run_t2.sh` does by default. Check GPU utilisation either way, right after
  launch: sustained utilisation below about 90% is a bottleneck to fix before
  the run continues, not one to note for later. A trainer pegged on CPU with
  idle generators is dispatch-bound; an idle trainer with pegged generators is
  data-starved.

  **Local and remote workers draw disjoint seeds.** Worker i of a pool
  draws `seed + i`; the remote pool starts at `GEN_SEED` and the local pool
  at `GEN_SEED + REMOTE_GEN` (`multinode_gen.sh`). With both started at
  `GEN_SEED`, local worker i repeats remote worker i batch for batch — a
  stream from 16 remote and 8 local workers held 49 duplicated batches in
  300. No recorded result used both pools at once.

  **The fifo mux is fair per source, not per worker.** Each input — every
  local worker, and the whole remote pool as one `nc` stream — is one source
  of a shared queue; when the trainer is the bottleneck each source gets
  about an equal share of reads, so many local workers leave the remote pool
  backpressured and idle. Keep `LOCAL_GEN` small beside a remote pool.

  **How many workers.** Generation scales with physical cores, then with
  clock speed: odin (64 cores, 128 threads) runs at 4.0 GHz up to 32 busy
  cores and drops to 3.1 GHz with all 64 busy, the same work per cycle, and
  hyperthreads add about 6%; use 96 workers.

  **Adding remote workers does not raise a rate the GPU is already setting.**
  At `REMOTE_GEN=120`, odin sat at a load average of ~11 out of its 128 cores
  with the generators backpressured, so when a cell runs slow, check odin's
  load before adding workers: if it is low, generation is not what limits you.

  Env vars: `BATCH_SIZE` (384), `N_STATES` (8), `RULE` (`single`), `GEN_SEED`
  (0), `REMOTE_GEN`, `LOCAL_GEN`, `PORT`, and `CONFIG`, which is REQUIRED — the
  script exits without it, because a corpus is one named file. No env var sets
  an augmentation rate: those are the config's. It pipes straight to a
  trainer, as the two canonical cells above do.

### Running two pipelines at once

Only on request. While a run trains, start nothing else on thor or odin — no
tests, no corpus generation, however brief: a run is a measurement, its timing
included.

**Give each run a distinct `PORT`.** The remote pidfile is keyed by it
(`/tmp/riscv-thoughts-multinode-remote.$PORT.pid`), and that file's stale-run
cleanup `pkill`s whatever PID it finds — so two runs sharing a port do not merely
fail to bind, the second reaps the first's healthy worker pool, and whichever
exits first tears down the other's pool and `rm -rf`s its shipped sources. The
shipped `REMOTE_DIR` is already unique (`mktemp`). Halve `REMOTE_GEN` per run so
the pools do not oversubscribe odin's 128 cores.

The probes `run_t2.sh` invokes read the shared corpus under `runs/eval/`. A
probe that writes its own corpus to a fixed `/tmp` path will fail the *other*
concurrent run's scoring with `Bad magic` while its own training completes
normally — so a `/tmp` corpus path in a probe needs `os.getpid()` in it.

**Not worth doing for throughput while one trainer keeps the GPU busy:** two
concurrent len=2 cells of the rename-equivariant phase's configuration ran at
15.5 ms/step each against 6.0 ms for one alone, 0.78× the aggregate, because
the GPU time-slices between them (EXPERIMENT_LOG, "Rename-equivariant T1/T2",
"Throughput"). Run cells
concurrently only when one alone leaves the GPU idle.

```bash
PORT=6464 REMOTE_GEN=48 RULE="cap=2" BATCH_SIZE=128 CONFIG=configs/<corpus>.json \
  ./multinode_gen.sh "$STEPS" | python scripts/train_t2_encoder.py … &
PORT=6465 REMOTE_GEN=48 RULE="cap=2" BATCH_SIZE=128 CONFIG=configs/<corpus>.json \
  ./multinode_gen.sh "$STEPS" | python scripts/train_t2_encoder.py … &
```

Remote operational facts:
- **`export MALLOC_ARENA_MAX=2`** is required in the remote pool script
  (`scripts/multinode_remote.sh`). Default glibc makes `8*ncpus` arenas per
  worker; on a 64-core box that makes `clear_page_erms` page-zeroing the #1
  hotspot. Don't remove it.
- `scripts/multinode_remote.sh` (shipped to the remote and invoked there by
  `multinode_gen.sh`) owns its lifecycle via a pidfile
  (`/tmp/riscv-thoughts-multinode-remote.$PORT.pid` — keyed by port so the
  cleanup is per-listener, not global) so a prior crashed run is cleaned up by
  the next. Its pipeline stderr persists to `/tmp/multinode-remote.log`
  (survives ssh teardown — read it for post-mortems).
- **The remote stream crosses `nc` as is**, RVT bytes already compressed
  per batch; a stream codec on top gains nothing (lz4 measured 3%). The
  odin↔thor link is gigabit, about 100 MB/s of RVT through this transport (ignore
  the 10 Gb/s the WSL2 virtual adapter reports in
  `/sys/class/net/eth0/speed`).
- **NVML cannot enumerate GPU processes under WSL2.** `nvidia-smi
  --query-compute-apps` (and so `nvitop`) lists one or none of several live
  trainers and reports `[N/A]` for memory. Judge a run by its own log's ms/step
  and the aggregate `utilization.gpu`; confirm a process is on the GPU with
  `grep -c 'nvidia\|dxg' /proc/<pid>/maps` if needed.
- `binary_stdout()` forces the fd to blocking mode because `tee` (and other
  consumers) flip pipes non-blocking, which would raise BlockingIOError mid-batch
  and truncate the reader (`datagen/__main__.py`, `binary_stdout`).

## Constants / token budget math

- `MAX_INSTR_TOKENS = 9`, `VOCAB_SIZE = 89` (`tokenizer/tokenizer.py` —
  both are computed, not literals; verify by importing, not by reading).
- A chunk's token budget: `target_max_tokens = max_chunk_len * MAX_INSTR_TOKENS`,
  then widened to `--max-invalid-window` if that is larger
  (`collect_into_batches`, `datagen/batch.py`). That widening is
  **unconditional** — the flag defaults to 32 and is applied even on a corpus
  with no invalid injection, so `--rule single` emits `max_tokens=32`, not 9.
- T1's TokenEmbedder needs `--max-window` (trainer default 72 = 8×9; the frozen
  T1 uses 32) to cover this. T2's encoder has no position table — it
  unrolls to each batch's actual instruction count, so there is no T2
  chunk-length flag.
- `N_REGS=32`, `MAX_INPUT_SLOTS=32`, `MAX_OUTPUT_SLOTS=16`, `AUX_CE_IGNORE=-100`
  (`datagen/compare.py`). `PC_REG=32`, `MEM_REG=33` are pseudo-slots
  (`datagen/compare.py`).

## Where things live / what's tracked

- `runs/<name>/` — checkpoints + hparams.json + losses.json + corpus.json
  (gitignored). `runs/t1_anchor_nb16_s256_b128` is the frozen T1;
  `runs/eval/` holds the shared held-out scoring corpora `run_t2.sh` writes.
  `.rvt` files are large binary; keep them out of commits.
- Pipeline regression tests: `scripts/tests/test_pipeline.py` (covers rule
  parsing, format detect/validate, mux modes, the pdeathsig orphan guard, and
  end-to-end 1-step train smokes). In the default `pytest` run; it is the slow
  part of it, since every case drives a CLI through a subprocess. Narrow to it
  with `python -m pytest scripts/tests`.
- This guide is the `datagen` skill (`.claude/skills/datagen/SKILL.md`), tracked
  by the `!.claude/skills/` exception in `.gitignore`. It loads on demand —
  invoke it before touching the pipeline rather than working from memory.

## Things this skill does NOT cover (read the code, don't guess)

- Loss math / what each aux head learns, and whether a clean corpus still needs a
  trainer-side validity weight — that's `compressor/train.py` + EXPERIMENT_LOG,
  not datagen. Don't assert training-loss behavior from this file.
- Throughput for any configuration other than the two cells above — the
  figures here hold only for the configuration they name and drift with
  machine and code; measure with `datagen -v` rather than quoting one.
