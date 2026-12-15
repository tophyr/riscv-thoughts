# Roadmap

What the project is trying to reach, what is left to do and in what order,
and where the work stands. Nothing here is a history.

- What a number means and when it can be trusted: [METRICS.md](METRICS.md).
- The evidence behind any result named here:
  [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
- The design and why it is shaped this way: [RISCV_DESIGN.md](RISCV_DESIGN.md).
- Generating data and running training: the `datagen` skill. Measuring a
  trained model: [probes/README.md](probes/README.md).

Chunk lengths are written `len=K`: `len=2` means chunks of two instructions.

## Mission

**T2 is done when its essence is a lossless behavioral description of its
chunk AND two chunks that compute the same function land on the same point.**
Neither implies the other; a model can score perfectly on one and fail the
other completely.

**Faithfulness — the essence determines the chunk's output values.** A next
tier can only recover what T2 preserved. Value prediction (vp) scores it: the
evaluator, handed the essence and the input values, must produce every output
value, at input states no model trained on — trained at a fixed set, it
stores answers instead of evaluating (METRICS.md). Exact vp at those states
is sufficient for faithfulness, not necessary.

**Equivalence — chunks that compute the same function collapse.** Two chunks
are equivalent when they compute the same function from the registers they
read to the registers they change, up to renaming — whatever their
instruction order or count, dead code or same-value writes (RISCV_DESIGN,
"Units, equivalence and distance"). "Two
token sequences mean the same thing if and only if they compress to the same
point" is the theory's definition of meaning (WHAT_IS_A_THOUGHT.md), so an
essence that separates `ADDI x1, x1, 256 ; ADDI x1, x1, -16` from
`ADDI x1, x1, 32 ; ADDI x1, x1, 208` is not a thought vector, whatever its vp.
Collapse has to follow from the function, including equivalences no generator
lists: collapsing the kinds the training data shows is necessary, not
sufficient.

The kinds the probes build, each read as the distance between the two
spellings' essences beside a near-miss, which must stay far. Distances are
chords between unit-length essences: 0 is one point, and two unrelated chunks
sit about 1.25 apart — short of perpendicular (√2), because the trained
distance target is tanh of the behavioral distance and stays below 1
(RISCV_DESIGN, "The ideal distance and the trained target"). The current model's distances are in the experiment
log's current phase.

| kind of equivalence | how it collapses |
|---|---|
| register rename, reordering of independent instructions, dead code, an instruction writing `x0` beside live ones, a commutative swap of two fresh inputs into a third register | by construction (RISCV_DESIGN, "Value numbering (GVN)") |
| a respelling, a reassociation, a cancelling pair | trained |
| a fold of two immediates (`ADDI`, `XORI`, `ANDI`, `ORI`, shifts) | trained |
| subtract then negate (`SUB t, a, b ; SUB t, x0, t` against `SUB t, b, a`); doubling twice against `SLLI` by 2; adding then subtracting one register | trained |
| a same-value write against its absence | trained |
| a commutative swap whose destination or operand is one of the swapped registers, shared, read again or another instruction's result | trained |

The trained kinds are collapsed by the behaviour anchor (RISCV_DESIGN,
"Collapse"). The guard on all of them is that inequivalent pairs stay apart:
the aliasing control, `x + x` against `x + y`, must sit at its behavioral
distance, about 1.05 on the scorecard's pairs. A collapse objective that
pulls inequivalent chunks together is a worse failure than loose collapse
(METRICS.md).

## Milestones

1. **[COMPLETE] Faithful at len=2, at unseen input states, from the essence.**
   T1's essence evaluates the scoring states exactly or all but a handful,
   its binding exact on every instruction; the T2 over it evaluates above 99%
   of them, binding exact on every chunk, trained with no equivalent pairs.
   The remaining errors concentrate in outputs that depend on three inputs
   (one instruction's result fed to another with a third input).

2. **[COMPLETE] Computed equivalents collapse at len=2, with no pairs.** The
   T2 collapses every two-instruction equivalence the probes build with no
   equivalent pair in training (Mission's table). Its aliasing control and how
   finely it separates comparison thresholds are task 1.

3. **Exact vp and collapse at len=4, then len=8** (task 3). A dead
   instruction's reads change the input list of about 16% of len=4 and 47% of
   len=8 chunks (EXPERIMENT_LOG, "T2 faithfulness", finding 13); they belong to
   the binding and are kept out of the essence at every length.

4. **Beyond the current instructions.** Everything above uses ALU
   instructions that write a register other than `x0`, all valid. Then:
   instructions that write no register (task 4), the PC and branches, memory,
   and longer, less regular chunks.

5. **T3.** Sequences of T2 chunks. T3 is the first tier that must combine
   bindings rather than emit them, so what a combined binding is gets decided
   before building (WHAT_IS_A_THOUGHT.md, "The Thought and Its Interface").
   With it, the binding's emitted form: per output register, the outside
   registers it depends on, in canonical role order (the batch will need to
   carry it), replacing the two ordered lists (`in_slot` / `out_slot`), which
   stay until then.

## Open tasks

In order, though tasks 1 and 2 are independent and can run side by side.
Tasks 1 to 3 are needed for the first complete result (milestone 3).

**What a run costs.** A T2 step takes about 15 ms on the GPU (about half of
it Φ), so 3M steps take about 12½ hours; a T1 step about 6 ms. Data comes
from 96 generator workers on a second machine (odin), which in steady state
supply about 75 T2 or 175 T1 batches a second against the 66 and 167 the
steps use, with every core busy and the gigabit link to it near its limit of
about 100 MB/s. A faster step needs cheaper generation and fewer bytes per
batch, or generation on the training machine. The Python left in generating
a batch is mostly drawing and aiming its input states
(`datagen/anchor_states.py`, `datagen/aim.py`), about a quarter of a T2
batch's time.

### 1. Φ's distances: the aliasing control, powers of two, thresholds

**The goal, as the project owner put it:** a representation of "what does
this graph compute" that links every instance of one function — every
spelling, every dataflow shape — to one point, with distances between
functions set by how differently they behave. Value prediction makes the
essence *sufficient* (distinct functions stay decodable); the behaviour
anchor Φ makes it *behavioural* (a function of what the chunk does, not how it
is written). Φ gives a **point per function**, not a region: equivalent
spellings share it, and similar functions (`ADDI 100`, `ADDI 101`) are nearby
points. Equivalences that come out equal by construction are the encoder's;
Φ handles the rest.

**A constraint the project owner set:** Φ is not defined by one fixed sample
of input states. A record at fixed states gives every function that agrees on
them one target and makes a comparison's threshold move in steps
(EXPERIMENT_LOG, "The behaviour anchor", finding 70).

Φ's design is RISCV_DESIGN's "Collapse" (finding 80). The frozen T1 is
`runs/t1_anchor_nb16_s256_b128`; the run settings are the `datagen` skill's
commands and `scripts/run_t2.sh`'s defaults. The T2 over it at 3M steps
(`runs/t2_len2_d512_b128_s3000000_dep4_vp12_pool16_dist1.0_anchor1.0_nb16_s256_alu_writers_chain010_degen025_aim050`,
`ckpt_3m`) collapses every probed kind against its near-miss — the folds at
0.13–0.29 against 0.50–0.85, the rest at 0.05–0.14 — with the binding exact,
and its essence sits 0.097 from Φ's point on randomly drawn chunks, against
Φ's own spread of 0.071 between draws (finding 80). What keeps this task open
is the other half of the Mission's guard: inequivalent chunks must sit at
their behavioural distance, and Φ places some of them short, so the essence,
following Φ, does too. Task 3 inherits whatever is left, since len=4 is held
to len=2's distances. No run-to-run floor has been measured for these models,
and each was trained once (METRICS.md, "A difference is only real against a
measured floor").

- **Φ places the aliasing control short.** `x + x` against `x + y` sits
  0.84 apart in Φ against a behavioural distance of 1.05, with the essence
  on Φ (0.866), while unrelated pairs at the same target distance are placed
  on it; the shortfall concentrates in chunks holding immediate and shift
  instructions (finding 80). Training on more immediate pairs moves it
  further short (0.83, finding 85). Not investigated: whether Φ's relational
  features tell one input read twice from two inputs, and how often the
  neighbours' register edits produce such a pair. If those pairs turn out
  to be rare in training, this is task 2's.
- **Φ reads an immediate's bits.** At T1 every power-of-two gap reads
  0.59–0.67 whatever its size (`ADDI` by 512 against a target of 1.06), though
  the neighbours include powers of two. Next: magnitude features beside the
  bits in `relational_features` — a smooth measure of output minus input, as
  the evaluator receives.
- **Threshold grading** at T1 — how well distances between `SLTI x, k` and
  `SLTI x, k + dk` track how often an input falls between them — is 0.296
  rank correlation (`probes/threshold_grading.py`), against 0.619 for finding
  76's T1, which had neither vp on Φ nor the neighbours; not investigated.
- **Attribution.** Finding 80's design differs from finding 79's in four ways
  at once (neighbours, 256 states, Φ width, batch size); separate them if one
  of the items above turns on one.

### 2. Train the rare shapes

The T2's remaining vp failures, and two loose results on the equivalence
side, are chunk shapes the training data holds too few of. The lever is the
data: reweighting the loss toward hard outputs fails because it amplifies the
same rare rows (EXPERIMENT_LOG, "T2 faithfulness", finding 17), and accuracy
on a rare shape tracks how many examples of it were seen, not their share
(finding 30).

- **vp is short of exact in three rare chunk shapes.** 85% of the 3M T2's
  failures lie in pairs of immediate instructions neither of which reads the
  other's result, split by whether the two share an opcode (22.8% of their
  values wrong if they do, 2.7% if not), and in composed chunks, where the
  second instruction reads the first's result (4.7%); together the three
  hold 13.7% of the scored values (EXPERIMENT_LOG, "The behaviour anchor",
  finding 82). Same-opcode pairs and composed chunks are learned given
  enough examples of them (findings 83, 86). A corpus dense in same-opcode
  pairs takes them to 8.1% wrong and vp to 99.35% in a 1M-step fine-tune,
  still falling, while register-register pairs, scarce in it, get worse
  (finding 85). Composed chunks track rows seen and have had no denser corpus
  yet: a chain rate (`chain.rate`, the share of chunks built composed) of
  0.25–0.35, the best range at a fixed budget in an earlier design (finding
  30, scored at 8 fixed input states, so a starting point rather than a
  result), is the next experiment; the current corpus uses 0.10. The anchor
  slows the immediate pairs: without it the same dense corpus cuts
  same-opcode failures 7× in 150k steps, but collapse loosens (finding 84).
- **The folds collapse looser than their targets.** The shift folds sit at
  0.23–0.29 equivalent, the essence still 0.24–0.29 from Φ's point there.
  Fold-shaped chunks come only from the chunks the generator deliberately
  builds that way (RISCV_DESIGN, "The behaviour anchor"); building more of
  them is the lever if training alone does not close it. The randomly drawn
  scoring corpus almost never holds them, so score folds explicitly.
- **Subtract then negate evaluates at 56%.** `SUB t, a, b ; SUB t, x0, t` is
  collapsed (0.054), but the evaluator is exact on 56% of input states,
  handed the essence or Φ's point alike; its wrong answers are near misses,
  not the sign-flipped value, and it improves with training — an evaluator
  still learning a rare shape (finding 80, `probes/flip_and_alias.py`). The
  scoring corpus almost never holds it, so its vp does not show it; building
  more such chunks is the lever if training alone does not close it.

**Steering the mix from the training signal.** A config fixes the data's
composition for the whole run, and at a fixed budget a denser shape buys its
accuracy with exposure to the others. A controller could instead re-measure
the failures by shape every so often and generate less of what is learned and
more of what is not. Prior work: Teacher–Student Curriculum Learning
(Matiisen et al., 2017), Automated Curriculum Learning (Graves et al., 2017),
DoReMi (Xie et al., 2023), Online Data Mixing (Albalak et al., 2023),
Prioritized Level Replay (Jiang et al., 2021, the closest: it tunes a
procedural generator's settings). To settle:

- drive on learning progress, not error level — a chunk whose T1 binding
  disagrees with the oracle can never be satisfied, however long it trains;
- the rarest error bucket (METRICS.md, "Reading the error budget") is about
  one error per batch, so smooth heavily;
- error is measured by chunk shape (finding 82), but the generator's knobs
  are the opcode mix, the chain rate and the share of chunks given a repeated
  opcode (`repeat`), so it needs a mapping or knobs per shape;
- a shape the mix starves is forgotten: register-register pairs at 3.3% of
  a corpus went from 0.15% to 0.25% wrong over a 1M-step fine-tune (finding
  85), so every shape needs a floor share;
- the pipeline runs one way behind a deep queue, so it needs a channel back
  to the generator or one stream per bucket;
- a run must record how its mix changed, and the cosine learning-rate schedule
  assumes a fixed distribution.

It has to beat the best fixed mix of shapes and steps on randomly drawn
chunks.

### 3. Carry len=2's collapse to len=4 (milestone 3)

The current configuration (RISCV_DESIGN, "Collapse") at len=4, held to the same guard: its aliasing control
and near-miss distances must not fall below the current model's at len=2.
Before training:

1. **Renaming in the distance target.** The target searches every
   assignment of one chunk's inputs to the other's only up to four input
   positions (len=2); longer chunks use the canonical assignment alone, and
   changing one immediate by one reorders the canonical inputs in 1.0–5.8% of
   pairs at len=2–8 (finding 43). Needed: an approximation of the best
   assignment — a search started from the canonical one, or a matching of
   positions by per-position distance — checked against the ideal distance
   (`probes/target_vs_ideal.py`).
2. **An evaluator that ignores its inputs' order.** The evaluator takes the
   chunk's inputs in canonical role order, ties broken by colour. From three
   instructions on, two interchangeable inputs can share a colour, the
   register number then decides their order, and a rename moves values
   between positions (finding 40). Embedding each (colour, value) pair with one
   shared layer and summing removes the order, and most of the evaluator's
   input layer with it. Needs a retrained T1 and a comparison against the
   current model.
3. **Input states at length.** With half of each chunk's training states
   aimed at its thresholds (RISCV_DESIGN, "Input states"), aiming straddles a
   comparison's threshold on nearly every chunk up to len=4 at 8 states, and an
   add's carry on 75% of chunks at len=2 but 20–23% at len=8 (52–60% with 16
   states); a comparison of a value computed through `AND`, `OR`, a shift or
   another comparison is reached on about 20% of chunks, since no single input
   puts such a result at the threshold. Measure at len=4, and use 16 states if
   8 leave carries uncovered; the evaluator runs once per state, so this costs
   step time.
4. **Chunk shapes at length.** The anchor places only shapes training shows
   (findings 64 and 66), and at len=4 a fold or cancellation can span
   instructions with others between them; the generator's tied chunks
   (`degenerate_chunk`) tie one later instruction to one earlier one. Measure
   how often len=4 training data contains each shape the probes build before
   training on it.

### 4. Instructions that write no register are invisible to the essence

Blocks milestone 4 — branches and stores are about a third of RV32I. Content
reaches the essence only through a register write (`value[out] = res` is
skipped when `out` is `x0`), so for branches and stores the op-cell's result
is computed and discarded: a valid instruction with no output and an invalid
input produce the same essence, and every branch lands on one point. For an
instruction writing `x0` this is correct — it is equivalent to its absence.

Designed, not built: route the op-cell's result into an extra **operation
slot** that renaming leaves in place, like `x0`, for every instruction. Open:
whether it keeps the last write or accumulates across instructions; what a
taken branch, whose only effect is on the PC, contributes; and keeping an
instruction writing `x0` invisible, since a slot carrying its content would
separate equivalent chunks. No value-prediction target for the PC exists
(`out_pcs`); decide one only when branches are in scope.

### 5. Give T1 a validity task

T1's essence length is meant to say whether its input is one complete, valid
instruction — near 1 if so, near 0 for part of one, a piece spanning two,
several run together, or random tokens (EXPERIMENT_LOG, phase 10). That is
what the streaming compressor (STREAMING_COMPRESSOR.md), which must find
instruction boundaries in a raw token stream, needs; a boundary detector
trained on an encoder without it stopped at about 70% (phase 9). The loss
exists (`(‖essence‖ − valid)²`, weight 0.1), but the current training data has
no invalid inputs, so every target is 1 and the current T1 cannot reject
invalid input. Every chunk T2 sees is valid, so this blocks only milestone 4.
Invalid inputs come from `datagen/invalidity.py`, enabled by an
`invalidity` block in the training-data definition (a file in `configs/`).

### 6. Replace the structural scaffolding with a learned pass

The liveness pass and the colouring are fixed rules, to be replaced by a
learned message pass over the same graph once collapse holds with them,
checked against them, and then deleted (RISCV_DESIGN, "What is built in for
good, and what is built in for now").

## Open ideas

Not scheduled; each needs a decision before it becomes a task.

### A cheaper evaluator

The twelve-layer evaluator runs once per (chunk, input state), at 8 states per
chunk. Its 1024 × 3616 input layer (3.7M weights) is sized for 32 input
positions when a len=2 chunk has at most 4, and its output for 16 outputs when
the chunk writes at most 2. Sizing both to the chunk length is the same math
at a fraction of the cost; mixed precision (branch
`experiment/bf16-autocast`) needs an equivalence check. Profile a step before
building either. Task 3's order-free evaluator removes most of the input
layer anyway.

### A smaller evaluator at T2

T2's evaluator is twelve layers because no shallow one evaluates a perfectly
described two-instruction chunk exactly (finding 34); T1's was chosen as the
smallest that reaches exact vp, so the essence does the most work. The same
rule at T2 would push the encoder toward descriptions a shallower evaluator
can read; one block applied repeatedly would shrink it without fewer layers.
Whether it matters depends on what the evaluator is: the measuring instrument,
not T3 — the next tier must *use* the essence, not *execute* the chunk — so its
size may be a cost of scoring rather than something the essence is graded on.

### Settings argued at 8 fixed input states

The chain rate and the architecture settings argued from vp in findings 21,
26, 29 and 30 were measured at 8 fixed input states, where the evaluator
stored answers (finding 32), and have not been re-derived at unseen states.
Re-check one when a decision turns on it.

### Instructions as small matrices along the bits

No compact embedding of a whole value makes the ALU linear (finding 62), but
every ALU operation is a small state machine run along the bit positions:
addition is a product of 32 two-by-two matrices on the carry, chosen by each
position's input bits; bitwise operations carry no state; shifts move
positions; a comparison is answered at the last bit. Machines compose into a
machine whose state is the pair of states, and a function's smallest machine
is unique up to a change of basis, so `ADD ; ADD` and `SLLI` by 2 would reduce
to one machine with no pair shown. A learned version would make composition
structural rather than learned. Open: a basis-independent way to compare
machines; how the state grows under composition; and what T3 would consume.
Worth building if the anchor's learned composition degrades at len=4.

## Long horizon

Loosened unit boundaries; eventually natural language (WHAT_IS_A_THOUGHT.md,
"Method vs. Cognition").
