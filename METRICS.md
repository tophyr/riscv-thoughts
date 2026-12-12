# Metrics

What each measurement means, what it does and does not certify, how far it
moves when nothing has changed, and the conditions under which a number from
it is true. Measured values and their evidence live in EXPERIMENT_LOG.md;
this file is the instrument, not the readings.

Terms used throughout:

- A **row** is one chunk in a training or scoring batch.
- **Input states** are the starting register values a chunk is run at to
  produce its targets (RISCV_DESIGN, "Data"). The code calls the drawn ones
  *anchor states* — both value prediction's and Φ's; the name is unrelated to
  the behaviour anchor.
- The **oracle** is the data generator's own analysis of a chunk, which
  computes its true outputs, its true binding and its other targets by
  running it and reading its dataflow (`datagen/`). Every score here compares a
  model against the oracle.
- A **corpus** is a stored set of generated batches. Scores are taken on
  fixed scoring corpora (`runs/eval/`), so every model is scored on the same
  rows at the same input states.
- A **configuration** is one setting of the model, its losses and its
  training data; a **run** trains one.

---

## vp — value prediction

**What it measures.** Given a chunk's input values, can its output values be
recovered from the essence? The evaluator (`vp_head`) is handed the
unit-length essence and, for each of the chunk's inputs in canonical role
order, its value and its colour, and predicts every register the chunk
writes, as a set matched to the outputs by the least-loss assignment
(`vp_loss`; RISCV_DESIGN, "Value prediction").

Each output has a **function**: the computation that turns the input values
into its value, such as `x + 1046` or `x & ~y`. The encoder never sees a
value, so a function is all a tier can hand on, and of the evaluator's inputs
only the essence should carry it. vp is the metric that matters because the
essence is what the next tier will consume: it can only recover what this
tier preserved.

**A second score checks that only the essence carries the function.** An
output's function could reach the evaluator another way — a *leak*; the route
that exists in principle is the input colours, which carry the wiring. The
project's main scoring script, the *scorecard* (`probes/frame_scorecard.py`),
scores every output a second time,
handing the evaluator another chunk's essence with the chunk's own inputs, and
reports that rate as the *leak check*. With no leak the evaluator is now
computing some other chunk's function and the rate collapses. It does not
reach zero, because two different functions agree on some inputs (two
comparisons that both return 0); that chance level is not measured. Only a
reading close to the model's own vp would indicate a leak.

**Quote the evaluator's shape with every vp number.** vp scores the essence
composed with the evaluator, and the evaluator is the only consumer a T2
essence has until T3 exists, so its capacity is an implicit claim about what
the next tier can read. A deeper evaluator makes `vp = 0` a weaker statement:
capacity granted to the readout is structure the essence no longer has to
expose. Both evaluators are stacks of fully connected layers with skip
connections and layer normalization. T1's is the smallest that reaches exact
results: three hidden layers of 1,024. T2's has twelve, because a readout that
cannot evaluate a perfectly described chunk exactly measures its own limit
rather than the essence's, and at two instructions every plain shallow readout
is such a readout (EXPERIMENT_LOG, "T2 faithfulness", finding 34). A T2 figure
is therefore read against the same evaluator handed a perfect description of
the chunk (finding 35); until a smaller evaluator reaches the same score, a T2
figure certifies less than a T1 figure of the same value.

**Score exact 32-bit matches, never per-bit accuracy.** The output is
discrete, and per-bit accuracy flatters a broken subset: a high per-bit score
can hide a much lower exact rate. The training loss is per-bit binary cross-entropy, which never
reaches 0 however good the model is, so it is a training signal and not an
acceptance criterion.

**What counts as solved** at a given chunk length: **100% exact on the
scorecard**, over a scoring corpus at input states the model never trained
on. The scorecard also reports the rate by the opcode writing each output and
by how many inputs the output depends on.

**A vp number in a training log is also unseen data**, since every batch is
generated fresh with fresh input states. It is noisy from batch to batch —
the draw decides how hard a batch's values are — and it is not exact match,
so the scorecard remains the criterion.

### What `vp = 0` certifies, and what it does not

An evaluator trained at a fixed set of input states can satisfy vp by storing
answers at those points instead of evaluating, and does (EXPERIMENT_LOG, "T2
faithfulness", finding 32). **So `vp = 0` certifies a function only at input
states the model never trained on.** Training draws fresh states for every
chunk (CLAUDE.md, invariant 1), so no input point repeats. Scoring uses one
fixed set of 64 states — a different set from the 64 witness states the
distance uses — drawn from a seed no training draw uses
(`heldout_anchor_states`), reached by generating the scoring corpus with
`datagen --heldout-anchors`. Its mix of value kinds is fixed separately from
training's, so tuning the training draw does not move the criterion. It holds
no negated pairs, so it tests carries through all 32 bits only through its
uniform values, and it is never aimed at a chunk's thresholds, so it reaches a
comparison's threshold only by chance.

**Score at all 64 states.** Near exact, a few states carry most of the
remaining errors (finding 34), so a score over a subset of them can be decided
by one hard pair of values.

**vp measures the evaluator's arithmetic as well as the essence's content.** A
slot holds a description of a function, and the evaluator must compute it at
the given inputs, so vp scores the two together. At one instruction a small
evaluator computes it exactly; at two, the evaluator's capacity is a live
confound in every vp number (findings 33–35).

**Do not attribute an error by reconstructing the instructions and running
them.** That measures instruction reconstruction and answers the question with
an emulator; if re-running the chunk is allowed, the compressed vector is not
being tested at all.

**vp scores T1 and T2 together, not T2 alone.** T2 takes each instruction's
operands and destination from T1's predicted binding, never from the tokens,
while the target comes from the oracle. Where the two disagree, T2 encodes one
chunk and is graded on another, and the row cannot be got right however good
T2 is. T1's binding comes from different heads, trained at a tenth of vp's
weight, so "T1 has perfect vp" does not make the T2 number T2's alone.
Re-check T1's binding ("Binding", below) after any change to T1. The combined
number is the acceptance criterion: a defect in T1's binding, in the input
states or in the oracle blocks "solved" as surely as one in T2.

### Reading the error budget

The scorecard reports rates by writing opcode and by input count. Finer axes
decide an output at chunk length 2 (two-instruction chunks); no current
scorer reports them:

- **sources** — whether the chunk's two instructions read a common register.
  One instruction reading a register twice (`ADD x3, x5, x5`) is a separate,
  benign case.
- **immediate** — whether any instruction carries one.
- **depth** — 1 when the instruction that wrote the output read only the
  chunk's inputs, 2 when it read the other instruction's result.

The unit counted is the **(row, output, input state) triple** vp supervises.
Report each bucket both as a rate and as its share of all failing triples (its
**error mass**): a rare bucket can be terrible and carry almost none of the
error, a common one excellent and carry most of it. **Cross the axes rather
than reading each alone**: a fix verified on one axis with the others held
easy can miss the cell where two conditions hold at once, which can carry
most of the error. The axes are specific to two-instruction
chunks and need revisiting at other lengths.

### A difference is only real against a measured floor

**Every comparison of configurations carries a null comparison** — the same
configuration trained twice on separately generated data — measured **on the
configuration under test**, because run-to-run spread differs widely between
configurations. Where the quantity compared is a
difference between frozen lower tiers, it is the lower tier that needs
replicating.

**Replicating means drawing new data, not only a new initialization.** The
generator's seed must change (the `datagen` skill), or the replicate sees the
same rows.

**Rows that share one setting but differ in another are not replicates**, and
neither are rows scored against different oracles. Pooling them manufactures
confidence.

**A floor belongs to the setting it was measured in.** It is unknown, not
approximate, once the chunk length, the frozen lower tier or the oracle
changes, and a claim against a model trained once needs its replicate first.

**To test whether a new loss can replace an existing one, train the new one
alone.** Trained on top of the term it may replace, it cannot show it
suffices or that it falls short.

**An aggregate that does not move is not evidence that nothing happened.** An
intervention can move individual constructed cases by many points while the
aggregate stays flat. Score a change on the population it targets.

### Conditions a vp number is only true under

- **The corpus it ran on.** A corpus of register-register instructions only
  excludes shapes such as `SLTIU` with a negative immediate and reads much
  lower error than the mixed corpus — a property of the corpus, not the
  model. Quote the mixed-corpus figure for statements about the model.
- **The target it was graded on.** Findings before 37 numbered a chunk's
  inputs and outputs by the order they are first read and last written (the
  *first-read frame*); later findings use the canonical role order. A model is
  scored on the target it trained on, so the two are not comparable. Findings
  37 and 38 grade each written slot's description; later findings grade the
  essence; and findings 37–39 handed the evaluator a commutative operation's
  two inputs in register-number order (EXPERIMENT_LOG, "The register frame",
  finding 40).
- **The chunk length.** Figures are per output and do not carry across
  lengths.
- **The rows seen.** vp keeps rising late into training, so two models
  compare only at equal rows seen — training steps times
  rows per batch — and batch sizes differ between configurations, so equal
  steps are not equal rows.

---

## Binding — the wiring the next tier is given

**At T1, the requirement is that T1's binding is the oracle's for every
instruction.** T2 never sees tokens: it takes each instruction's operands and
destination from T1's binding (`_t1_predicted_wiring`), so a mis-wired
instruction hands T2 a different chunk from the one it is graded on.

**Score it per instruction, exactly, as T2 consumes it.** `scripts/eval.py`
(`t1_binding_accuracy`) counts an instruction correct only if its predicted
(first input, second input, output) equals the oracle's, `x0` where one is
absent. **Solved is 100%.** It also lists every operand form below 100% — `x0`
as a source, a register read twice, a destination that is also a source —
because a binding defect typically fails whole forms while the aggregate stays
high. Do not score per register: an average over 32 slots reads 1.000 when one
instruction in seventy is wired wrong.

**At T2 the binding is a chunk's interface**, which T3 will connect on. Its
required form is a graph — which outside register feeds which operation and
which register receives which result; its current form is two lists, the
inputs in first-read order and the outputs in last-write order, so the score
certifies the current form, not the required one (RISCV_DESIGN, "The tier
contract"). `scripts/eval.py` (`t2_exact_binding`) decodes the lists as T1's
are decoded — `live_in` and `live_out` give the count, `in_slot` and
`out_slot` the order — and counts a chunk correct only if both equal the
oracle's. **Solved is 100%.** It breaks the score down by chunk shape: one
instruction reading the other's result, both reading a common input, a write
overwritten unread, a read the output ignores, `x0` or repeated operands, a
destination that is also a source.

Both scores follow the oracle's definitions: every write counts, so
`ADD x5, x5, x0` reads and writes `x5`, and a dead instruction's reads are
inputs.

---

## Equivalence collapse

**The requirement:** two chunks that compute the same function land on the
same point. A kind of equivalence is scored as the distance between
equivalent essences against the distance between unrelated ones — its
**separation**, larger is better. Distances are chords between unit-length
essences (RISCV_DESIGN, "Collapse").

`scripts/eval.py` reports three distances, of different kinds:

- **rename** — a chunk against itself with its registers renamed. Renaming
  only reorders the encoder's slots, so this reads about 0 for any model at
  all: it shows the encoder is intact, not that training worked.
- **behavioral** (the label `eval.py` prints; not the behavioral distance of
  RISCV_DESIGN) — a chunk against itself with a commutative instruction's
  operands swapped. It mixes two populations (`probes/swap_classes.py`,
  `probes/frame_scorecard.py`): swaps of two fresh inputs into a third
  register, equal by construction, which read rounding noise; and swaps whose
  destination is one of the swapped operands, or whose operand is another
  instruction's input or result, which only training of the op-cell
  collapses. The mean is mostly the first population's zeros, so a small
  value does not show the second collapses; the probes report it separately.
- **distinct** — unrelated chunks, the separation's denominator.

**Pass `--gvn-chunk-len` equal to the model's chunk length.** `eval.py` builds
its own pairs, four instructions long by default, so a two-instruction model
scored without it is scored on chunks it never saw (`scripts/run_t2.sh`
passes it).

**`probes/additive_fusion.py` scores a kind `eval.py` cannot**: two
instructions of one opcode writing one register, against the same result
reached by splitting the immediates differently, and against a different
result as the denominator. It builds the chunks directly and takes distances
— no fitted readout — and checks every pair on the emulator.

**At T1 the scorecard scores partner groups**: spellings of one function from
a curated list of single-instruction equivalences, grouped by the function
computed — copying a register, writing zero, doubling, the sign test, loading
a constant (`datagen.generate.PARTNER_GROUPS`). It reports the distance
between two spellings, which must be about 0, and between a spelling and the
group's *contrast*, an instruction that computes something else. Every
spelling is checked on the emulator.

**A contrast is a near-miss, so a small separation can be correct.** Under the
behavioral distance a pair is meant to sit as far apart as it behaves
differently, and some contrasts differ from their group at a single input
(`SLTI x, 1` against the sign test differs only at x = 0). Read the equivalent
row against 0 and the contrast row against its behavioral distance, not the
ratio.

**`probes/near_miss.py` measures the grading directly**: `ADDI` with immediate
k against k + d for gaps up to 700, `ADD` against `SUB`, `SLLI` by 3 against
by 4, each beside the target distance. A graded space keeps k + 1 well inside
k + 700; a space that only separates puts every inequivalent pair near √2.
Read the grading off gaps that are not powers of two: a power-of-two gap
changes one or two bits of the constant, so a space that reads the constant's
bits places it near whatever its size.

**A separation ratio under about 10× is no evidence.** Its denominator is a
mean over a few hundred pairs of a near-zero quantity, dominated by its tail,
so two data draws of one configuration can differ widely, and scorers can
disagree on the direction of smaller gaps. Rank configurations
on vp instead, against a floor measured on the configuration under test.

**Collapse and vp are both required.** A vp gain that undoes collapse is a
regression; and a collapse objective can buy its gain by pulling inequivalent
chunks together, so the **aliasing control** — `x + x` against `x + y`, which
look alike but are not equivalent (`probes/frame_scorecard.py`) — and the
near-miss rows guard every collapse objective.

---

## Φ — the behaviour anchor

Φ is the target each essence is pulled onto (RISCV_DESIGN, "The behaviour
anchor"), so whether the space is right comes in two parts: whether Φ puts
each chunk where its behaviour says, and whether the essence reaches Φ.
Separate measurements answer each, and a result is read off the one that
answers the question asked: an essence can sit exactly on a Φ that is wrong,
and a correct Φ can be one the essence has not reached yet.

**Φ's noise sets the resolution of everything else.** Φ averages over input
states drawn fresh each time, so one chunk's Φ from two independent draws
lands some distance apart — Φ's *noise*. It falls with the square root of the
number of states, so it is quoted with that number. No distance involving Φ
that is smaller than its noise at the same number of states is resolved:
not a Φ-to-Φ distance, and not an essence's distance to Φ.
`probes/phi_agreement.py` reports it at 64, 256 and 1,024 states, and
`probes/threshold_grading.py` beside its Φ distances.

**Landing: the essence's distance to Φ.** How far an essence sits from its
chunk's Φ. A single draw of Φ carries its noise, so read this against the
noise at the same number of states; only the excess above it is the
essence's own miss. Taken against Φ averaged over many draws, where Φ's noise
is small, the distance is the miss itself. It is reported per kind of chunk,
and an average over randomly drawn chunks says little about a rare shape: a
rare shape can sit far off Φ while random chunks sit close (EXPERIMENT_LOG,
finding 80, has a case).

**Placement: Φ's distances against the behavioral targets.** Whether Φ itself
puts a pair of chunks as far apart as their behavioral distance says, read by
target band beside unrelated pairs at the same target
(`probes/flip_and_alias.py` for the aliasing control,
`probes/threshold_grading.py` for comparison thresholds). A shortfall that
unrelated pairs at the same target do not share is Φ misplacing that kind of
pair; one they share is the distance regression's weighting of far pairs
(RISCV_DESIGN, "Collapse"). If the essence sits on Φ, a placement error shows
up unchanged in the essence's distances, and no amount of landing fixes it.

**Decodability: the evaluator handed Φ's point.** The evaluator is scored on
Φ's point in place of the essence (`probes/phi_agreement.py`), and also on
the essence moved the same distance in a random direction, as the control.
The three readings separate three causes for a chunk the evaluator fails:

- Φ's point decodes and the essence does not: the encoder has not reached its
  target yet.
- Neither decodes: the evaluator cannot compute this function, wherever the
  essence lands.
- The essence decodes and Φ's point does not: Φ's target is a point value
  prediction cannot work from, which the vp term on Φ exists to prevent.

A fresh evaluator trained on a frozen model, one reading the essence and one
reading Φ (`probes/fresh_heads.py`), separates Φ's decodability from the
trained evaluator's habits.

**Agreement: the gradient cosine between vp and the anchor.** On a set of
chunks, the cosine between the gradients the vp term and the anchor term put
on the encoder's parameters, with Φ held fixed (`probes/phi_agreement.py`).
Positive means the two pull the encoder the same way, so a kind of chunk
that lags is undertrained, not contested; near zero means they pull
independently, often because one has little left to pull; negative means
they conflict, and training longer will not resolve it. It is a property of the current model and the chunks it
is taken on, not of the losses in general.

**The training log's Φ terms are training signals, not scores.** `an` is the
anchor loss, the mean squared distance between each essence and that batch's
single draw of Φ. It cannot fall below Φ's own spread around its average —
the essence can at best land on the average — so it never reaches zero and
its floor rises as the number of states falls. `vpΦ` is the vp loss on Φ's
point, a per-bit loss like vp's and asymptotic in the same way. `ds` is the
distance regression on Φ's points, over the batch's pairs and each chunk's
neighbours; no arrangement meets every target, so it does not reach zero
either. All three are noisy from batch to batch and say nothing about a rare
shape; the probes above are the measurements.

---

## Two metrics that are inert

**Length as validity** is a health check, not a live objective, whenever the
training data holds no invalid inputs: every validity target is then 1 and the
evaluator normalizes the essence anyway. Essences should have length near 1; a
drop in that fraction is a symptom to chase. No scorer reports it.

**Reconstruction** — decoding the essence back to instructions — has no
scorer (DECODER_STRATEGY.md).

---

## Probe methodology

A **readout probe** is a small network trained on a frozen model to test what
a representation contains. It misleads in recurring ways:

- **A probe scoring below the model's own trained head is measuring the
  probe**, an under-powered or data-starved readout read as missing
  information.
- **A probe scoring near the most common answer's frequency has learned
  nothing**: at an 88% base rate, 88% means it answers by default.
- **A probe read through a fixed consumer reports the lesser of the
  consumer's ceiling and the representation's quality.** Before using one,
  check that the consumer, handed perfect inputs, clears the difference
  between the models it compares (finding 34 gives a case where it did not).

Calibrate every probe against a quantity known independently, and check its
score against the base rate before believing it.

**A hard subset is a harder question, so scoring it lower proves nothing on
its own.** To break that confound, hand the readout what the hard case must
compute (the true intermediate value), or better, use a measurement with no
fitted readout at all — build the inputs directly and take a distance between
essences; the results that have held up are of this kind. Asking for a
quantity whose difficulty does not vary with the subset is not enough: the
recovery of one immediate can vary severalfold across readout designs that
differ only in depth and in fitting per subset or pooled, and then the spread
is the probe's. Report both fitting modes.

**To locate a loss, measure one quantity at every stage and find where it
drops** — for an immediate, in T1's essence, T2's written slot, the pool's
view of that slot and T2's essence. One such measurement can rule out
several explanations at once.

**To size a suspected bottleneck, refit it for one task and sweep its width**,
which separates "too narrow" from "below its own ceiling because it is
shared".

**A defect whose cost falls on rows other than those carrying it is
invisible to any split of the data.** Where a defect can make two different
inputs collide, build both sides of the collision and vary one thing.

**Diagnose before training.** Probe frozen models until the diagnosis yields a
falsifiable hypothesis, then spend GPU time only on testing it.
