# Roadmap

What is left to do, in order. Nothing here is a history.

- How a number is measured, what it certifies, and how far it moves when
  nothing changed: [METRICS.md](METRICS.md).
- The evidence behind any result named here:
  [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
- The architecture and why it is shaped this way:
  [RISCV_DESIGN.md](RISCV_DESIGN.md).
- Running a training cell or a corpus: the `datagen` skill. Scoring a frozen
  checkpoint: [probes/README.md](probes/README.md).

## Mission

**T2 is done when its essence is a lossless behavioral description of its
instruction chunk AND two chunks that compute the same function land on the same
point.** Neither implies the other; a model can score perfectly on one and fail
the other completely.

**Faithfulness — the essence determines the chunk's output values.** A next
tier can only recover what T2 preserved. `vp` scores it: an evaluator handed
the essence and the input values must produce every output value. The encoder
never sees a register value, so the essence is a symbolic description and the
evaluator must evaluate it, at anchor input states it never trained on — with
a fixed set it stores answers instead (METRICS.md). `vp = 0` at held-out
anchors is sufficient for faithfulness, not necessary.

**Equivalence — computed equivalents collapse.** Two chunks are equivalent when
their externally visible register inputs and outputs are identical, whatever
their instruction count, final PC, instruction order, or dead and same-value
writes; PC is not an independent output. "Two token sequences mean the same
thing if and only if they compress to the same point" is the framework's
definition of meaning (WHAT_IS_A_THOUGHT.md), so an essence that separates
`ADDI r1,r1,256; ADDI r1,r1,-16` from `ADDI r1,r1,32; ADDI r1,r1,208` is not a
thought vector regardless of its vp. Collapse has to follow from the function,
including equivalences no generator enumerates; collapsing the classes the
training mix lists is necessary, not sufficient.

Where each equivalence class stands. Equivalences come in two kinds. Those
that leave the chunk's live dataflow graph unchanged — a rename, a reordering,
dead code — give the encoder identical input, so they collapse **by
construction** (RISCV_DESIGN.md, "GVN"). Those where two different graphs
compute one function — `ADDI x,x,1; ADDI x,x,1` against `ADDI x,x,2` — collapse
only if training pulls them together. The behaviour anchor (RISCV_DESIGN.md,
"Collapse") does that with no pairing: each essence is pulled to a learned
function of its behaviour, so every spelling of one function has one target.

The table gives essence distances on the T2 of EXPERIMENT_LOG, "The behaviour
anchor", finding 67 — trained with no equivalent pairs, 1M steps — 2,000
pairs per class (`probes/frame_scorecard.py`, 1,000 for
`probes/novel_equivalences.py` and `probes/partner_chunks.py`). A distance is
the chord between unit essences: 0 is the same point, and two unrelated
chunks sit at about 1.25. Each class is read beside a *near-miss*, the same
pair with one detail changed so they are no longer equivalent, which must
stay far:

| equivalence class | equivalent pair, against its near-miss |
|---|---|
| register rename, reordering of independent instructions, dead code, an x0-write beside live instructions, a commutative swap of two fresh operands into a third register | 0 by construction |
| a respelling, a reassociation, a cancelling pair | 0.0008–0.042 against 0.75–0.88 |
| a fold of two literals (`ADDI`, `XORI`, `ANDI`, `ORI`, shifts) | 0.040–0.071 against 0.41–0.85 |
| a negation flip through `SUB` from x0; doubling twice against `SLLI 2`; an add then a subtract of one register | 0.065; 0.030; 0.061, against 0.91; 1.12; 0.89 |
| a same-value write against its absence | 0.022 against 0.85 |
| a commutative swap whose destination or operand is a swapped register, shared, read again or another instruction's result | 0.0009–0.020 |

The guard on all of this is that inequivalent pairs stay apart. The aliasing
control, `x+x` against `x+y` — one spelling with an operand repeated, which a
rename cannot reach — reads 0.727 against 1.249 for unrelated chunks at T2,
where its behaviour puts it at 1.02 (finding 67), and 1.088 against 1.122 at
T1 (finding 65). A collapse objective
that pulls those together is a worse failure than loose collapse (METRICS.md).

## Milestones

1. **[COMPLETE] Faithful at len=2, at held-out anchors, from the essence.** The
   frozen T1 (`runs/t1_anchor_degen_500k`, EXPERIMENT_LOG, "The behaviour
   anchor", finding 65) evaluates all 2,457,600 held-out (chunk, state,
   output) triples exactly with a three-layer residual vp head, its emitted
   wiring exact on every instruction. The T2 over it, trained with no
   equivalent pairs, is at **99.5638%** after 1M steps, 21,089 failing
   triples of 4,835,008, one seed, binding exact on every chunk; outputs that
   depend on three inputs (one instruction's result fed to another with a
   third input) are at 88.0% and everything else above 99.5% (finding 67).
   Phase 16's paired T2 failed 21,248 at 1M and 5,006 at 3M (EXPERIMENT_LOG,
   "The register frame", findings 60 and 61), so configurations are compared
   at a stated step budget.

2. **[COMPLETE] Computed equivalents collapse at len=2, with no pairs.**
   Finding 67's T2 collapses every two-to-one equivalence the probes build
   and every named rewrite with no equivalent pair in training (Mission's
   table). Its aliasing control and threshold resolution are task 1.

3. **vp = 0 and collapse at len=4, then len=8** (task 2). A dead instruction
   is 15% of len=4 and 46% of len=8 chunks (finding 33); its reads are in the
   binding and pruned from the essence at every length.

4. **Beyond the happy path.** Everything above is writers-only (R/I-type ALU,
   valid, non-x0). Then: no-write instructions (task 3), PC/branches, memory,
   longer and looser chunks.

5. **T3.** Sequences of T2 blocks. T3 is the first tier that must combine
   bindings rather than emit them, so what a *composed* binding is gets
   decided before building (WHAT_IS_A_THOUGHT.md, "The Thought and Its
   Interface"). With it, what the binding heads emit: per output register,
   its external input registers in canonical role order (`out_inputs` already
   ships it), replacing the ordered input and output lists (`in_slot` /
   `out_slot` ListMLE), which are unchanged until then.

## Open tasks

In order. Tasks 1 and 2 are required for the MVP.

### 1. Φ as the space: an expectation over fresh states, calibrated at short range

**The goal of this task, in the user's words:** a representation of "what
does this graph compute" that links every instance — every spelling, every
dataflow shape — of one function to one point, with distances between
functions set by how differently they behave. Value prediction makes the
essence *sufficient* (distinct functions stay decodable); the behaviour
anchor Φ makes it *behavioural* (a function of what the chunk does, not how
it is spelled). Φ assigns a **point per function**, not a region: equivalent
spellings share it, and similar functions (`ADDI 100`, `ADDI 101`) are
nearby points. Structural equivalences (rename, reorder, dead code) are the
encoder's by construction; Φ handles the rest.

**A constraint the user set.** Do not define Φ by a fixed sample of the input
space: a record at fixed witness states gives functions that agree on them
one target and turns a comparison's threshold into a staircase (EXPERIMENT_LOG,
"The behaviour anchor", finding 70).

**The design** (RISCV_DESIGN.md, "Collapse"; finding 80). Φ is an
importance-weighted expectation over 256 anchor states drawn fresh for each
row, of a relational encoding of each state's outputs against its inputs, 64
wide. The distance term acts on Φ only, as two means: every two real rows
(long range), and each row against its 16 neighbours, near copies only Φ sees,
recorded at the row's own states (short range). The same vp head decodes Φ's
point and the essence; the essence is held by the anchor and vp alone. 128 real
rows per batch, learning rate and warmup scaled with it, compared at equal rows
seen. Frozen T1 `runs/t1_anchor_nb16_s256_b128`; the commands are the
`datagen` skill's and `scripts/run_t2.sh`'s defaults.

**Where it stands** (finding 80, at 3M steps, the rows seen of finding 67's
1M): every probed class collapses against its near-miss — the folds 0.13–0.29
against 0.50–0.85, the negation flip, doubling twice and add-then-subtract
0.05–0.14 — and the binding is exact. vp is 99.11% against finding 67's
99.56%, with three-input outputs ahead (91.4% against 88.0%). The essence
decodes the two-instruction shift folds 95–98% and sits 0.097 from Φ's point
on natural chunks (Φ's own spread between draws: 0.071). The aliasing
control is 0.866, short of its behaviour (1.05) because Φ places it short. Checkpoints at 900k and 3M are in
`runs/t2_len2_d512_b128_s3000000_dep4_vp12_pool16_dist1.0_anchor1.0_nb16_s256_alu_writers_chain010_degen025_aim050`
(`ckpt_900k`, `ckpt_3m`).

**Speed.** Φ's relational layer is a fused Triton kernel
(`compressor/phi_kernel.py`) that builds each pair's features in registers
and never writes per-(state, output, input) tensors to memory; it equals
the PyTorch form to summation order in FP32 and to the same TF32 rounding
in training (`compressor/tests/test_phi_kernel.py`); the state MLP and
weighted mean after it are fused too; its tiles hold (state, output) rows
with no padded outputs. A T2 step takes 15.4 ms at about 4 GiB on the GPU
(was 80 ms at 22 GiB), of which Φ's kernels are 8.4 ms, and the GPU is idle
0.35 ms of it; each batch's host-to-device copy overlaps the step before
(`_H2DStager`). Nsight Systems traces the captured step; PyTorch's profiler
sees no kernels under WSL2.
Generation's per-chunk records are compiled Rust (`datagen/native`, datagen
skill), and odin's 96 workers alone feed both tiers: T2 at its GPU floor,
15 ms/step and about 97% busy (3M steps in about 12½ h, finding 80's 900k
in about 4 h); T1 at 6 ms/step, about 85% busy (1.5M in about 2½ h). In
steady state odin's pool supplies about 75 T2 or 175 T1 batches/s, against
the 66 and 167 the steps draw, with every core busy and the gigabit link
near its ceiling of about 100 MB/s of RVT. A faster step at either tier
needs both cheaper generation and fewer bytes per batch, or generation on
the training machine; the Python left in a batch is mostly the anchor-state
draw and aim (`datagen/anchor_states.py`, `datagen/aim.py`), about a
quarter of a T2 batch's generation time.

**Open on this line, after that:**
- **vp to the bar** at equal rows seen: 99.11% against finding 67's 99.56%
  at 3M steps; the failures concentrate in `ADDI` (96.2%), `XORI` (97.0%) and
  `ORI` (97.9%) as writing opcode.
- **The folds' collapse** is looser than their targets: the shift folds sit
  at 0.23–0.29 equivalent, the essence still 0.24–0.29 from Φ's point there.
  They come only from the chunk-level degenerate edits; raising their density
  in the corpus is the lever if training alone does not close it. Score folds
  explicitly: the natural held-out corpus almost never holds them.
- **Φ reads an immediate's bits.** Every power-of-two gap reads 0.59–0.67
  whatever its size (`ADDI` 512 against a target of 1.06), though the
  neighbours include powers of two. Next: magnitude features beside the bits
  in `relational_features` (a smooth scalar of output minus input, as the vp
  head receives).
- **Threshold grading** at T1 fell to 0.296 rank correlation
  (`probes/threshold_grading.py`), from 0.619 before vp on Φ and the
  neighbours; not investigated.
- **Attribution.** Finding 80 changed four things at once against finding 79
  (neighbours, 256 states, Φ width, batch size); bisect if a later result
  turns on one of them.
- **The negation flip evaluates at 56%.** `SUB t,a,b ; SUB t,x0,t` is
  collapsed (0.054), but the vp head is exact on 56% of states, handed the
  essence or Φ's point alike; its wrong answers are near misses (a median of
  1 bit wrong), not the sign flip, and it rose from 16% at 900k, so this
  reads as an evaluator still learning a rare shape (finding 80,
  `probes/flip_and_alias.py`). Natural held-out chunks almost never hold it,
  so their vp does not show it; its density in the corpus is the lever if
  training alone does not close it.
- **Φ places the aliasing control short.** An operand repeated (`x+x`)
  against two (`x+y`) sits at Φ 0.84 against a behaviour of 1.05, with the
  essence on Φ, while unrelated pairs at the same target are placed on it;
  the shortfall concentrates in chunks holding immediate and shift
  instructions (finding 80). Not investigated: whether Φ's relational
  features register one input read twice against two inputs, and how often
  the neighbours' register edits produce an aliasing pair.
- **Wiring hazard.** Φ's constant tensors must be module buffers: creating
  one inside the forward is a host copy, which the captured training step
  forbids (the unit tests run uncaptured and miss it; a short compiled smoke
  run catches it).

**Running and scoring it.** A run directory keeps only its latest `t2.pt`,
and `run_t2.sh` scores only at the end; to score at a stated rows-seen
budget, copy `t2.pt` and `hparams.json` aside when the log passes that step
(or stop the run there) and run `probes/frame_scorecard.py`,
`probes/novel_equivalences.py` and `probes/partner_chunks.py` on the copy.
`run_t2.sh` calls a bare `python`, so activate `.venv` before it.

### 2. Carry len=2's collapse to len=4 (milestone 3)

Task 1's cell at `LEN=4`, scored against the same guard: its aliasing
control (0.834 against 1.265 unrelated at len 2, finding 80) and near-miss
distances must not fall with the rest. Before training:

1. **The rename in the distance target.** The target minimises over every
   mapping of one chunk's inputs onto the other's only up to 4 input
   positions (len 2); longer chunks ship only the canonical-order mapping,
   and changing one immediate by one reorders the canonical inputs in
   1.0–5.8% of pairs at len 2–8 (finding 43). Needed: an approximation of the
   minimum — a search started from the canonical mapping, or a matching of
   positions by per-position distance — checked against d\*
   (`probes/target_vs_ideal.py`).
2. **An evaluator that ignores its inputs' order.** The evaluator
   concatenates the chunk's inputs in canonical role order, ties broken by
   colour. From three instructions on, two interchangeable inputs can share a
   colour, the register number then decides their positions, and a rename
   moves values between positions (finding 40). Embedding each (colour, value)
   pair with one shared layer and summing removes the order, and most of the
   input layer with it. Needs a remint of T1 and a comparison against
   finding 67.
3. **Anchor states.** On the chain-0.10 writers corpus with half the states
   aimed (`datagen/aim.py`), aiming straddles a comparison's threshold on
   nearly every row up to len=4 at 8 states, and an add's carry on 75% of
   rows at len=2 but 20–23% at len=8 with 8 states (52–60% with 16),
   and a comparison of a value computed through `AND`/`OR`/`ANDI`/`ORI`, a
   shift or another comparison on about 20% of rows, since no single input
   puts such a result at the threshold. Measure at len=4; use 16 states if 8
   leave carries uncovered. The evaluator runs once per state, so this is the
   step-time cost.
4. **The chunk shapes at length.** The anchor places only shapes training
   shows (findings 64 and 66), and at len=4 a fold or cancellation can span
   instructions with others between them. `degenerate_chunk` ties one later
   instruction to one earlier one; measure how often the len-4 corpus makes
   each shape the probes build before training on it.

### 3. No-write instructions are invisible to the essence

Blocks milestone 4 (~⅓ of the ISA). Content reaches the essence only through a
register write (`value[out] = res` is gated on `out != 0`), so for branches and
stores the op-cell result is computed and discarded: valid-no-output and
invalid windows produce the identical essence (cos 1.0000), and all branches
collapse to one point. For an x0-write this is correct — it is equivalent to
its absence.

Designed, not built: route the op-cell result into a non-renameable
**operation slot** (seeded zero, fixed under rename, like x0) for every active
instruction. Open: last-write or accumulation across instructions; what a
taken branch, whose only effect is on the PC, contributes; and keeping an
x0-write invisible, since a slot carrying its content would separate
equivalents. No PC-effect vp target ships (`out_pcs`); decide one only when
branches enter scope.

### 4. Give T1 a validity task

T1's output norm is meant to say whether its token window is one complete,
valid instruction — near 1 if so, near 0 for a partial one, a window spanning
a boundary, several run together, or random tokens (Phase 10) — which is what
a segmenter reading a raw token stream needs; a gate trained on an encoder
without it plateaued at ~70% (Phase 9). The loss exists (`(‖essence‖ −
valid)²`, `valid_weight` 0.1), but the writers corpus has no `invalidity`
block, so every target is 1 and the current T1 cannot reject invalid input.
Every chunk T2 sees is valid, so this blocks only leaving the happy path.
Invalid windows come from `datagen/invalidity.py` via a config's `invalidity`
block.

### 5. Replace the structural scaffolding with a learned pass

The liveness pass and the colouring are exact rules, to be replaced by a
learned message pass over the same graph once the collapse scorecard holds
with them, checked against them, and deleted (RISCV_DESIGN.md, "What is built
in for good, and what is built in for now").

## Open ideas

Not scheduled; each needs a decision before it becomes a task.

### Evaluator throughput

The twelve-layer evaluator dominates a T2 step: it runs once per (row, anchor
state), 3,072 times per step at 8 states, and its 1024×3616 input layer
(3.7M weights) is sized for 32 input positions when a len-2 chunk has at most
4, and 16 output slots when it has at most 2. Slicing both to the chunk
length's bound is the same math at a fraction of the cost; BF16 autocast
(branch `experiment/bf16-autocast`) needs an equivalence check. Profile one
compiled step before building either. Task 2's order-free evaluator removes
most of the input layer anyway.

### Steer the corpus mix from the training signal

A config fixes its composition (opcode mix, `chain.rate`) for the whole run,
but at a fixed budget a higher composed-chunk rate buys depth-2 accuracy with
depth-1 exposure, and depth-2 accuracy tracks the number of composed rows
seen, not their share (EXPERIMENT_LOG, "T2 faithfulness", finding 30). A
controller could generate less of what is learned and more of what is not.
The lever is the data: reweighting the loss toward hard slots failed because
it amplifies the same rare rows (finding 17). Prior work: Teacher–Student
Curriculum Learning (Matiisen et al., 2017), Automated Curriculum Learning
(Graves et al., 2017), DoReMi (Xie et al., 2023), Online Data Mixing (Albalak
et al., 2023), Prioritized Level Replay (Jiang et al., 2021, the closest
match: a procedural generator's settings). To settle:

- drive on learning progress, not error level — ~3% of len=2 chunks have T1
  wiring that disagrees with the tokens and can never be satisfied;
- the rarest error bucket is about one triple per batch, so smooth heavily;
- error is measured on sources × immediate × depth (METRICS.md) but the
  generator's knobs are opcode mix and `chain.rate`, so it needs a mapping or
  new knobs;
- the pipeline is one-way behind a deep queue (`--mode weighted` biases
  order, not count), so it needs a back-channel or per-bucket streams;
- a run must record its mix trajectory, and the cosine LR schedule assumes a
  fixed distribution.

It has to beat the best fixed (rate, steps) pair on the natural corpus.

### A smaller vp head at T2

T2's head is twelve residual layers because no plain ReLU head evaluates a
perfectly described two-instruction chunk exactly (finding 34); T1's was
chosen as the smallest that reaches exact vp, so the essence does the most
work. The same criterion at T2 would press the encoder toward descriptions a
shallower head can read; a recurrent head (one block applied repeatedly) would
shrink it without fewer layers. Whether it matters depends on what the head
is: it is the measuring instrument, not T3, and the next tier must USE the
essence, not EXECUTE the chunk — so its size may be a cost of scoring rather
than a property the essence is graded on.

### Settings argued at 8 fixed anchors

The chain rate and the architecture settings argued from vp (findings 21, 26,
29, 30) were measured at 8 fixed anchor states, where the head stored answers
(finding 32), and have not been re-derived at held-out anchors. Re-check one
when a decision turns on it.

### Instructions as small matrices along the bits

No compact embedding of a whole value makes the ALU linear (finding 62),
but every ALU operation is a small state machine run along the bit
positions: addition is a product of 32 two-by-two matrices on the carry,
chosen by each position's input bits; bitwise operations carry no state;
shifts move positions; a comparison is answered at the last bit. Machines
compose into a machine whose state is the pair of states, and a function's
minimal machine is unique up to a change of basis, so `ADD;ADD` and
`SLLI 2` would minimise to one machine with no pair shown. A learned version
would make composition structural rather than learned. Open: an invariant
to compare machines by, since raw entries depend on the basis; state growth
under composition at length; and what T3 would consume. Worth building if
the anchor's learned composition degrades at len=4.

## Long horizon

Loosened boundary supervision; eventually natural language
(WHAT_IS_A_THOUGHT.md, "Method vs. Cognition").
