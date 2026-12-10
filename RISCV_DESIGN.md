# RISC-V Thought Compression Testbed

## Purpose

Use RISC-V instruction sequences as a domain with exact, computable
semantics to validate the theoretical framework described in
WHAT_IS_A_THOUGHT.md. The key advantage over natural language: semantic
equivalence is provable via execution, and semantic distance is
measurable via machine-state comparison. This eliminates the probe
coverage problem that made natural language training intractable.

This is not a binary analysis tool. It is a testbed for studying
whether learned compression produces vector spaces with smooth,
factored, interpolable geometry — and whether search-based decoding
can invert the compression. RISC-V is chosen because it admits exact
measurement of the properties the theory predicts.

---

## Why RISC-V

**Small, regular ISA.** RV32I base integer instruction set has 40
instructions. Fixed 32-bit instruction encoding. No variable-length
complexity, no legacy cruft, no implicit flags register. The vocabulary
is tiny compared to x86 (~1500 instructions) or even ARM.

**Exact semantics.** Every instruction's effect on machine state
(32 registers + memory + PC) is fully specified. Two instruction
sequences are semantically equivalent if and only if they produce
identical machine states for all valid inputs. This is testable by
execution on concrete inputs and provable via symbolic execution for
bounded sequences.

**Computable distance.** The "semantic distance" between two instruction
sequences is the difference in their output machine states when both run on
the same inputs. It is continuous and exact — no probes, no approximation, no
coverage gaps. The distance this project trains on is defined in "Collapse: a
behavioral distance on the essence".

**Free training data.** Generate random instruction sequences, execute
them, record machine states. Generate equivalent sequences via known
transformations. The supply of training pairs with exact equivalence
labels and exact distance measurements is unlimited.

**Natural hierarchy.** Tokens → instructions → register-state
transformation blocks → functions → programs. Each level composes
the level below with well-defined semantics. The hierarchy is
inherent in the computational structure, not imposed by the
architecture. Critically, the same compression-and-search framework
applies at each level transition (T0→T1, T1→T2, etc.) — the
mechanism is uniform, only the content changes.

The level-by-level units we test against:
- **T1 thought** = one complete RV32I instruction (single
  syntactic unit on a token stream).
- **T2 thought** = one register-state transformation block: a
  maximal contiguous subsequence of instructions where only the
  LAST may be a memory access (load/store) or control-flow change
  (branch/jump). Termination at memory ops keeps T2 bounded —
  inside a thought, only register state evolves, which is finite.
  Termination at control flow is the standard basic-block boundary.
- **T3 thought** = function-like unit (sequence of T2 blocks), not yet
  defined further.

These are chosen unit definitions for benchmarking the recursive
shift-reduce machinery, not declarations about cognition. See
WHAT_IS_A_THOUGHT.md "Method vs. Cognition" for the framing.

**Structural validity is cheaply testable.** Unlike natural language
(where words are open-class and new ones can be coined freely), RV32I
instructions are a closed, well-defined set. Any proposed T0 token
sequence can be cheaply validated: is this a legal instruction? Does it
have a valid opcode, valid register numbers, and an in-range immediate?
This gives a free structural filter on top of the compressor's semantic
scoring during search-based decoding.

---

## Tokenization

**Structural, one token per instruction field** (`tokenizer/`): an opcode
token, register tokens, and an immediate spelled as hex digits — `add x5,x3,x7`
→ `[ADD] [X5] [X3] [X7]`, and `addi x5,x3,42` → `[ADDI] [X5] [X3] [H0] [H2]
[HA]`, with a `NEG` prefix for a negative literal. Field widths are per
instruction type, so the longest instruction is a J-type at nine tokens.

Structural beats raw bytes (four byte tokens per instruction) because it hands
the model instruction boundaries, field types and opcode identity for free,
and there is no reason to make it learn what the ISA specification already
defines. Immediates are digit-level rather than one token per value so that
numerically close literals share structure; a value-per-token vocabulary would
make every immediate an unrelated symbol.

---

## Data Generation

### Equivalence pairs (paraphrases)

Two instruction sequences are equivalent when they compute the same function
from input registers to output registers. Transformations that preserve it:

- **Register renaming**: swap all uses of x5 with x7 (and vice versa),
  adjusting all reads and writes. Output semantics identical modulo
  register naming.
- **Instruction reordering**: reorder independent instructions (no
  data dependency between them).
- **Dead or no-op instructions**: insert an instruction whose result is
  overwritten before anything reads it, or one that writes x0 (hardwired to
  zero).
- **Respelling**: one function written with different opcodes —
  `slli x5, x3, 1` ↔ `add x5, x3, x3`, `xor x5, x5, x5` ↔ `addi x5, x0, 0`.
- **Commutative operand swaps**: `add x5, x3, x7` ↔ `add x5, x7, x3`.
- **Folds, cancellations and reassociations**: `addi x5, x3, 500; addi x5,
  x5, 500` ↔ `addi x5, x3, 1000`, and their kin.
- **Same-value writes**: `addi x5, x5, 0` against its absence.
- **Load-store reordering**: reorder loads/stores to non-overlapping
  memory addresses.

Each transformation type produces a different kind of "paraphrase" —
analogous to cross-lingual translation in the natural language setting.
The compressor should map all equivalent sequences to the same point. The
first three leave the chunk's live dataflow graph unchanged, so the encoder
collapses them by construction (see "GVN: the invariant essence is the
value-number"); the next four are trained by the collapse objective, which
the behaviour anchor gives one target per function (see "Collapse");
memory ops are out of scope.

### Near-equivalence pairs (controlled distance)

Modifying one instruction — `addi x5, x0, 42` → `addi x5, x0, 43`, or
`add` → `sub` — gives a chunk whose outputs differ from the original's by a
measurable amount. The behavioral distance between every two chunks of a
batch is the graded target that trains smoothness (see "Collapse").

### Data pipeline

Generation, dataflow analysis, execution at anchor states (the input
register files a chunk's value-prediction targets are computed at) and the
training targets all run in `datagen`, which streams self-describing batches
(the RVT wire format) to a trainer on stdout. Execution uses this project's
own RV32I emulator (`emulator/`); no hardware and no external simulator. The commands, flags, wire format and
multinode operation are the `datagen` skill.

---

## Compressor Architecture

### The tiers, bottom-up

**T0 → T1** compresses one instruction's tokens to one vector. It is the
atomic building block rather than a thought itself: two `ADD`s with different
operands should be near each other and still distinguishable.

**T1 → T2** compresses a sequence of T1 vectors to one block vector. The block
is a register-state transformation block — a maximal run of instructions where
only the last may touch memory or control flow (see "Why RISC-V" for why the
unit is defined there) — so inside a T2 thought only register state evolves,
and the terminating instruction commits its effect. T2 is the first level
corresponding to what the theory calls a thought: a compressed representation
of a computation, where data flow and register dependencies are what must be
captured.

The same compression-and-search mechanism applies at both levels, and the same
decoder architecture that lowers T1→T0 should lower T2→T1. The only difference
at the T0 boundary is that the output must discretize into a finite token
vocabulary.

### Encoder design

The encoder is the **rename-equivariant register-state machine** described in
the next section — one shared core for every tier, trained end-to-end with the
behavioral loss set. It emits an *essence* (what the unit computes) and a
*binding* (which registers it reads and writes). At T1 a small transformer
(`TokenEmbedder`, `compressor/model.py`) turns each instruction's opcode and
immediate tokens, with the register tokens masked out, into the content the
core threads; registers reach the core only as wiring. The essence width
(`d_out`) follows the information content: a single T1 instruction is bounded
(opcode ~6 bits, up to 3 registers ~5 bits each, immediate ~12 bits ≈ ~30
bits), so T1's is small (64); a T2 chunk composes several functions and
needs more (512). Err toward too small rather than too large — overcomplete
spaces enable shortcut solutions (see TRANSFERABLE_LESSONS.md lesson 6).

---

## Rename-Equivariant Compressor

The encoder at every tier. Its evidence is in EXPERIMENT_LOG, phases 14–16;
this section is the rationale for *why* it is shaped the way it is.

### The nuisance variable is register naming

A tier T_n maps a unit of computation to a vector whose geometry encodes what
the computation *does*, so behaviorally-equivalent programs land in the same
place and the *operator* is the macro organizer of the space. For RISC-V
chunks the nuisance variable is **register naming**: `add r5,r3,r4` and
`add r9,r1,r2` compute the same function with different labels. The
representation must treat the *operation* as the essence and the *register
binding* (which physical register plays which role) as a secondary,
recoverable coordinate — not the other way around.

### The symmetry, and why a rename cannot be a vector addition

A register rename is a permutation π ∈ S₃₂ acting on register names. We want
the encoder to be **equivariant**: `enc(π·C) = ρ(π)·enc(C)` for a
representation ρ that is a group homomorphism (`ρ(π∘σ) = ρ(π)·ρ(σ)`). The
operator-essence part should be **invariant** (an add is an add); the binding
part should **transform predictably** with π (king − man + woman ≈ queen, but
for register roles).

A rename **cannot** be modeled as adding a per-rename vector. If
`ρ(π) = "add v_π"`, the homomorphism law forces `v_{π∘σ} = v_π + v_σ`. For
any transposition t, `t∘t = identity` ⇒ `0 = v_id = 2·v_t` ⇒ `v_t = 0`, and
since transpositions generate S₃₂, **every** v_π = 0. `(ℝ^d, +)` is
torsion-free, but permutations are built from finite-order elements; a
homomorphism into it kills all torsion → kills everything. This is not a
training difficulty — it is a theorem. An additive "consistent displacement"
objective trained against it scores held-out renames at the random baseline
(EXPERIMENT_LOG, phase 13, "Pairwise behavioral geometry").

The right structure is an **orthogonal / permutation representation**:
`ρ(π) = R_π`, a permutation matrix acting on **register-indexed**
coordinates. O(d) is full of finite-order elements (a swap needs `R² = I`, a
3-cycle `R³ = I` — both exist), so the torsion problem vanishes; it is
norm-preserving (renames must not change validity, which rides on magnitude);
it is exact and identical across all inputs; and it never enumerates the 32!
permutations (a homomorphism is fixed by where it sends ~31 generators).

### The essence/binding split is emergent, not imposed

Do not hand-partition the vector into "these dims = operator, those =
binding." Once S₃₂ acts on a register-indexed space, the space decomposes
canonically into isotypic components: the **invariant** (symmetric) subspace
and its equivariant complement. Operator-essence = the rename-invariant
(symmetric) component — *what* the model routes there is learned; *that* it
exists is forced by the symmetry. Binding = the equivariant per-register
deviations that π permutes. The one structural commitment is that the
representation carries a **register axis** (the entities the symmetry
permutes) — categorically like a GNN's node axis or a CNN's spatial axis.
Exact by-construction equivariance *requires* it; you cannot make an
unstructured flat vector equivariant by construction.

### SSA makes the split structural

The chunk's dataflow graph in static single assignment (SSA) form — every
computed value a node with its own id, every read an edge to the node that
produced it — already isolates register identity. A physical
register name appears in exactly two places — the **input leaves** (live-in
registers) and the **output bindings** (which register holds each final
value); everything in between references operands by SSA id, the
rename-invariant canonical form. So a rename touches *only the boundary*; the
interior is bit-identical. The invariant essence (interior computation) and
the equivariant binding (boundary register-assignment) are SSA's own
structure, surfaced — not a split we invent.

### The register-state machine

Realize the encoder as a register-indexed state machine over the dataflow:

- State `S ∈ ℝ^{n_regs × d_value}` — the running essence bound to each
  register; `d_value` is also the essence width (`d_out`).
- Seed each input register with its **structural colour** in the chunk's
  dataflow graph (below) — distinct, anonymous, deterministic, and free of the
  order the instructions are written in.
- For each instruction in order: **read** the operand slots' states, apply a
  shared **op-cell** to produce the result essence, **write** it to the
  destination slot (functional, SSA-style — one-hot read/write, no in-place
  scatter, so the step captures cleanly into a compiled CUDA graph).
- Chunk representation = the final state `S`. Essence = a
  permutation-invariant **attention pool** over the WRITTEN slots — the
  chunk's multiset of output descriptions (each unwritten slot enters the
  pool as one constant key and value, so only how many slots were written
  reaches the essence from them). The essence holds nothing about where its
  inputs sit or in what order anything happened; binding = the per-slot
  structure, read back by the binding heads.

**The pool's per-head value width is a capacity ceiling, separate from the
essence width.** The pool runs `k` attention heads over the 32 slots and
concatenates their outputs, so each head contributes `d_value / k` of the
essence. If all heads share one value projection, a slot reaches the essence
only through that single `d_value / k`-wide image (plus its `k` attention
logits) — the essence can be 256 wide while its capacity for any one slot is 16.
Each head therefore gets its **own** slice of a `d_value`-wide projection, as in
standard multi-head attention, which makes a slot's image in the essence
`d_value` rather than `d_value / k`. This also decouples two things that would
otherwise trade against each other: heads exist to content-address *different*
written slots, and under a shared projection adding heads to separate more slots
narrows what each one can carry. The ceiling binds on whichever field carries
the most entropy: an opcode survives a narrow channel, a 12-bit immediate does
not (EXPERIMENT_LOG, finding 16).

**A slot describes a function, it does not hold a value.** Nothing in the
encoder ever sees a register's contents: the per-step content is the
instruction's opcode and immediate, and the wiring says which slots are read and
written. So a slot's state is a symbolic description of the computation that
produced it, and every consumer — the pool, the binding heads, the
value-prediction head through the pool — reads descriptions rather than
numbers. The value-prediction head is therefore an *evaluator*: it is handed
the chunk's input values separately and asked to apply the described function
to them.

**Folding a chain's literals serves evaluation as well as collapse.** When a
slot's operand is another instruction's result, its description combines two
operations that each carry a 12-bit literal. A description that holds the two
literals separately, rather than their sum, makes the evaluator decode each
literal out of a continuous code and carry-propagate it, and those operations
do not compose in one readout pass; widening `d_value` does not substitute for
the fold (EXPERIMENT_LOG, findings 17 and 21, measured on encoders trained
without the collapse objective). So folding is an encoder-side property worth having for
its own sake, not only for the equivalence collapse that motivates it (see
"Collapse"): it is what lets a description be evaluated in one step.

This is equivariant by construction: renaming registers permutes which slots
are read and written, so `S` permutes and the symmetric-pool essence is
invariant — *exactly*, with no training. Equivariance is exact precisely
because there are **no per-register learned parameters**: the only
register-indexed input is each leaf's colour, itself a function of the wiring
alone, and reads/writes are pure one-hot tensor ops. Anything added to the
pool's input must likewise be register-indexed, or the invariance stops being
exact.

Each slot carries three channel groups, all placed through the register
one-hots and so all equivariant: **value channels** (set on write, preserved
on read — the dataflow state the op-cell threads, which makes multi-hop
value-numbering correct), **event channels** (accumulate read/write events
with order timestamps, so which registers are read and written, and in what
order, are recoverable from the emitted object; a pure value-state records
only writes), and the leaf's **colour** (below). The value channels and each
written slot's own colour reach the pool; the colour is nonzero
exactly when the output overwrote a register the chunk reads, which is what
tells an in-place write from a copy (see "The behaviour the distance
measures"). The read pulse is content-dependent, so a behaviorally-irrelevant
read (`AND rs1,x0`) is distinguishable from a relevant one.

**Operand order is consumed by the op-cell and nowhere else.** The op-cell sees
the opcode (as content) and both operands in one activation, so it can use the
roles for `SUB`/`SLT`/`SRL` and symmetrize them for `ADD`/`AND`/`OR`/`XOR` —
every commutativity is left to it. Value prediction alone leaves it
incompletely learned (EXPERIMENT_LOG, finding 36); the collapse objective
teaches it (see "Collapse"). The pool is a symmetric sum that never
sees the instruction content, so any channel fed to it is used unconditionally; no order of
any kind reaches it.

**Leaf identity for input registers (subtle but essential).** The state machine
has to seed each register slot before the first instruction reads it, and that
seed faces four requirements. Inputs must be **distinguishable** where the
register function distinguishes them, so that `add r2,r3` does not collapse
onto `add r2,r2`. They must carry **no intrinsic identity**, because a
per-register learned embedding `f(r)` would have to be constant to be
equivariant, which destroys distinctness. The seed must be **deterministic**:
the random-node-feature trick from graph learning — a tag sampled fresh per
chunk — satisfies the first two but is redrawn on every forward pass, so the
same instruction compresses to a slightly different point each time it is seen
(EXPERIMENT_LOG, phase 14), which contradicts the framework's foundational claim that a compressor is a
deterministic function (WHAT_IS_A_THOUGHT.md) and leaves invariance to the seed
a *learned* property a change can silently regress. And the seed must be **free
of the linearization**: a seed taken from textual first-read order makes two
chunks that compute one function in a different instruction order seed their
leaves differently and part (see "GVN").

A leaf's **structural colour** meets all four: a role-aware Weisfeiler–Lehman
colouring of the chunk's dataflow graph, computed from the wiring the lower
tier emits — dead instructions pruned by a backward pass from the final
writers, every operation's two read roles ordered — and realised in the
encoder as a fixed number of rounds of message passing with fixed random
matrices (`RegisterStateMachine._prepass`), the colouring `datagen.signature`
computes with strings. Two leaves of one colour are symmetric: exchanging
them cannot change any output. A leaf read in both roles of one operation
carries a different colour from one read once, so `x+x` and `x+y` stay apart;
a leaf shared by two instructions differs from one read by either alone; the
two leaves of `ADD x5,x1,x2` carry different colours too, since the encoder is
not told that `ADD` commutes, and collapsing the swap is the op-cell's to
learn. The colour is placed through the same one-hots as every other
register-indexed quantity, so a rename permutes it with the slots and
equivariance is exact; it is a function of the graph alone, so a reordering
of independent instructions or a dead instruction's insertion leaves every
colour bit-identical, and the essences of such pairs are bit-identical on an
untrained model (`probes/frame_scorecard.py`). The colouring is scaffolding —
see "What is built in for good, and what is built in for now".

**None of this is a configuration option.** The colour seed and the pool over
written slots are the only values any tier uses, and the code carries no
branch for an alternative.

### The tier contract — never re-embed tokens

**T_{n+1} consumes only the output of T_n, never raw tokens.** Every tier
emits an `(essence, binding)` object: an essence vector (rename-invariant,
"what this unit computes") and binding references (which registers, in which
roles, as equivariant indices into the register axis). The binding is a graph —
which external register feeds which operation role and which receives which
result. The binding heads emit it flattened into two ordered lists: the inputs
in first-read order and the outputs in final-write order (`in_slot`,
`out_slot`; see "Training").

A tier's emission is therefore a **pair, not a single vector** — there is no
concatenation step, and `encode_state` returns the two separately. Across the
tier boundary the essence crosses as a float vector and the binding as integer
slot indices (`argmax`/top-k of the score heads). The essence is the *thought*;
the binding is the *interface*. WHAT_IS_A_THOUGHT.md ("The Thought and Its
Interface") carries the conceptual consequences — thought arithmetic is defined
on the essence only, the hierarchy propagates a vector space plus a graph,
expression inverts a pair, and the binding is what makes *composing* two
thoughts determinate rather than ambiguous. Note the division that follows: a
unit's INTERNAL wiring is absorbed into its essence (a chunk whose second
instruction consumes the first's output has that in the vector), while the
binding carries only its EXTERNAL interface — what it reads from outside and
what escapes to outside.

- **T1** (one instruction): the state machine with `seq_len=1`, its per-step
  content the embedded **opcode + immediate tokens** (registers stripped to
  wiring). Essence = the operation; binding = the register filling each role.
- **T2** (chunk): the *same* machine over K steps, its per-step content the
  **frozen T1 essence** for that instruction — *not* a re-embedded opcode. The
  op-cell takes `[T1_essence_i, operand_states]`; the wiring (which registers
  each instruction reads/writes) comes from **T1's predicted binding**, so the
  experiment genuinely tests whether T1's emission is sufficient for the next
  tier. If a tier re-derives its inputs from raw instructions, it has bypassed
  the tier below and the hierarchy is broken. ("T1 essence ≈ a function of
  opcode" does **not** license "so T2 can embed opcodes itself.")

T1 is therefore literally T2 with `seq_len=1`: the only legitimate difference
between the tiers is the ingestion front-end and the hyperparameters.

**The lower tier's loss set IS the contract, and it is under-specified.** A tier
is frozen before the next one trains, so whatever its own losses shaped into its
emission is exactly what the next tier receives — value prediction and the
behavioral distance term define the essence's content, the binding losses
define the interface, and the next tier gets no vote. Two consequences follow, and both are load-bearing:

- The binding losses carry weight 0.1 against value prediction's 1.0, yet the
  binding is what the next tier routes its wiring on. The interface is optimised
  at a tenth of the priority of the content it carries.
- Satisfying the contract does not determine downstream usability. T1s that
  are each exact on their own value prediction yield T2s that differ by more
  than T2-level run-to-run spread, and the T1s' binding accuracies do not rank
  them (EXPERIMENT_LOG, finding 25).

So the only real test of a tier's emission is training the tier above it. A
lower-tier scorecard verifies that tier is intact; it cannot rank candidates.

### GVN: the invariant essence is the value-number

**Global value numbering (GVN)** is the compiler analysis that assigns every
computation in a program a *value number*, so that two computations receive the
same number exactly when they are guaranteed to produce the same value. It is
the standard name for the property this encoder has to have, and "GVN collapse"
throughout these documents means the degree to which equivalent computations
land on one point.

The rename-invariant essence *is* a value-number — two computations producing
the same value get the same essence; different values stay apart.
What collapses **structurally** (free, from the core): a register rename (the
equivariant state), and everything that leaves the dataflow graph unchanged —
reordering independent instructions, inserting a dead instruction, an
x0-write beside live instructions — because the leaf colours and the written
descriptions are functions of the graph alone and the pool reads written
slots only. The essence IS a canonical form of the live dataflow graph, with
every operand role ordered. What is *not* structural and the targets do not
impose: every commutative swap except one of two fresh inputs into a third
register, which is a rename of them (the op-cell receives its operands in the
other order and is told nothing about which operations commute), and every
algebraic equivalence — identities, cancellations, a fold of two literals
into one. A chunk carrying those is labelled by what it reads and
writes, not by the shorter chunk it is equivalent to; collapsing them is the
essence's job, pursued as equivalence rather than as correctness. Distinct
behaviors must stay apart — the essence is behavioral, not a syntactic hash.

**The frame the essence is graded in is the register frame.** Which register
feeds which role and which result lands where is the chunk's interface and
belongs in the binding (WHAT_IS_A_THOUGHT.md, "The Thought and Its
Interface"), so no input or output is numbered by textual order anywhere in
the essence's supervision — only the binding heads' order targets use it:
value prediction is evaluated on every written output at once, handing
the evaluator the essence and the chunk's inputs' values and colours in
canonical role order (see "Value prediction reads the essence" and
"Training"), and the targets are the raw register values. Numbering inputs
and outputs by first-read and final-write order instead grades the essence on
one linearization of the chunk and separates reordered, dead-code-bearing and
same-value-writing equivalents (EXPERIMENT_LOG, finding 36).

### Value prediction reads the essence

Value prediction (vp) trains a head, the *evaluator*, to predict each output
register's value after the chunk from the chunk's input values. The next tier
consumes the essence, so the essence is what value prediction has to grade. An evaluator handed each written slot's own description
certifies the slots and leaves the pool unshaped: every value is recovered
while the essences of unrelated chunks barely separate (EXPERIMENT_LOG,
finding 38). So the evaluator is handed the unit-normalized essence and the
values and colours of the chunk's inputs in canonical role order, and
predicts every output at once — never an output's own description
(`vp_loss`, `compressor/train.py`). Each slot's description is then shaped by
what the essence must carry, and unrelated chunks' essences separate (finding
39). Exact evaluation from the essence implies the written slots carry their
functions: a slot's row is the only route its function has into the essence.

**The outputs are a set, so the evaluator predicts a set.** A chunk with two
outputs pools two functions into one vector. Asking the evaluator for one
output at a time needs a name for that output that is free of register names
and of instruction order, and every such name is a canonical order of the
chunk's outputs: the wiring cannot provide it (the wiring of `ADD
x3,x1,x2; SUB x4,x5,x6` maps onto itself by exchanging the two instructions
with their registers), and an order taken from the outputs' descriptions,
filed into the pool, cannot be continuous — a small change that swaps two
outputs' ranks refiles both, and near-misses that swap sit about 0.3 further
from their distance targets than those that do not (EXPERIMENT_LOG, "The
register frame", finding 58; findings 39–46 for the orders tried). So no
output is named. The evaluator emits one prediction per possible output, and
the predictions are matched to the chunk's outputs by the assignment of least
loss (`vp_assignment`: every permutation up to four outputs, greedy past
that). The readout keeps an order of its own prediction slots; the essence,
which the next tier consumes, depends on none. Handed every input of the
chunk and no name for the output, the evaluator has to work out which inputs
each output reads, so it needs more training to reach the same accuracy: at
equal steps it fails more often than an evaluator handed each output's own
inputs by name, and given three times the steps it fails less, with the
essence's discontinuity at a swap 4–5× smaller (EXPERIMENT_LOG, "The register
frame", findings 60 and 61).

The evaluator's input colours come from the wiring-only colouring, so the
only route an output's function has to the evaluator is the essence; a scorer
checks this by handing each chunk's evaluator another chunk's essence
(METRICS.md, "vp").

### Collapse: a behavioural space, and the essence placed on it

Two chunks that compute one function must land on one point, and two that
compute different functions must land as far apart as they behave
differently. The space is meant to be graded, not only partitioned: `ADDI x,k`
and `ADDI x,k+1` should sit nearer each other than `ADDI x,k` and
`ADDI x,k+512`. The space is defined by Φ, a learned function of each
chunk's behaviour (the behaviour anchor, below), and the essence is pulled
onto Φ's point. Φ's points are spaced by a distance regression: every two
rows of a batch have the chord between their unit-normalized points matched
by MSE to √(2d), where d is their **behavioral distance** (`distance_loss`,
`compressor/train.py`; with the anchor off, the regression acts on the
essence directly). That makes d the target cosine distance: equivalent rows
coincide, rows that behave entirely differently are orthogonal, and no pair
is asked to be anti-aligned, which would make one point the arithmetic
opposite of another. Asking unrelated rows to be
antipodal instead cannot be met — no set of points on a sphere has a mean
pairwise chord above √2 — and a loss measured on the cosine itself would lose
its gradient at collapse; the chord keeps it linear there.

No geometry meets every target exactly, so the loss decides where the
leftover distortion falls. Meaning (distance 0) and smoothness (small
differences stay small) are both local properties, so the distortion belongs
on the far pairs: each pair's error is weighted by 1 / (c + ε), c its target
chord, as in Sammon's stress, continuously in the target and independent of
how many equivalent pairs a batch holds. ε is the chord of the smallest
nonzero target the distance can hold — one witness state differing by 1 in a
full-range register, 0.073 — below which two targets are not told apart
(`distance_loss`, `DISTANCE_EPS`).

**The behaviour the distance measures.** A chunk's behaviour is its map on the
register file, up to a rename: each register's value after the chunk as a
function of the register file before it. A register the chunk leaves holding
what it held is no output, so `ADDI x4,x3,42 ; ADDI x7,x7,0` is equivalent to
`ADDI x4,x3,42`, while `ADDI x4,x3,42 ; ADDI x8,x7,0` is not — the copy
destroys x8's value. Which register an output lands in is binding; whether it
lands on a register the chunk reads is a relation between binding entries
that every rename preserves, and it is behaviour. Smoothness then places
`x7 += 1` one small step from `x7 += 0`, which is no output, and `x8 = x7 + 1`
far from both. So the essence has to see, for each output, which of the
chunk's inputs it overwrites.

**The ideal distance.** d\*(A, B) is the minimum over renames π (x0 fixed) of
the root-sum-square over registers of the per-register distance between A's
register file after s and B's after π·s, each per-register distance the mean
over input states s of the doubly-logarithmic difference below
(`datagen/ideal.py` computes it exactly in the rename, slowly). Four
properties make it the reference:

- *Meaning*: d\* = 0 exactly when the two chunks are equivalent.
- *Behaviour only*: d\*(A, C) = d\*(A′, C) whenever A ≡ A′; nothing computed
  from a spelling enters.
- *Continuity*: a minimum over continuous terms, so a small change to one
  chunk's behaviour moves d\* a little, and no discrete choice inside it can
  flip.
- *No correspondence prior*: two chunks' registers are matched by the rename
  that makes them closest, not by an order fixed per chunk.

A root-sum-square over registers rather than a mean is what keeps d\* a
function of behaviour: a mean divides by a count of registers, and adding a
register that never changes would then move every distance.

Partner pairs change which pairs are sampled, not d\*. They stand in for the
function only if their structure carries nothing a model could learn instead:
every pair is one local edit in otherwise identical context, so a collapse
learned from them may be a collapse of the edit, and only equivalences the
generator never produces can tell the two apart.

**The trained target** (`register_distance_targets`, `compressor/train.py`) is
tanh(d\*) computed over a fixed set of 64 witness states, its rename
restricted to what a batch can carry. Each chunk's inputs are put in a
**canonical role order** (`datagen/roles.py`): an input's fingerprint is the
chunk's outputs, and its own register's value after the chunk, over a fixed
family of states in which it holds one value and every other input a second,
so it depends only on the input's role and on whether the chunk overwrites
it; inputs are ordered by Weisfeiler–Lehman refinement over these and over the
same fingerprints taken pairwise, and a class left with several inputs has one
member, chosen by the encoder's colour, singled out and the refinement
repeated. Inputs the function ignores are dropped first. Input i is then
placed on position perm[i] of the 2K register positions of a K-instruction
corpus (`n_positions`), taking that column of the witness state, every other
register 0; the witness states have each state's registers shuffled, so no
position is special. `precompute_chunk` ships, for every placement perm
(`placements`), the final value on each position — the new value if the chunk
wrote that register, the placed value otherwise, so an unchanged register
contributes nothing — and the final value of each register written but not
read (`rf_pos`, `rf_wo`).

For two rows, the target compares the first at its canonical placement with
the second at every placement and keeps the cheapest; positions are compared
one to one, and the written-only registers by the cheapest permutation, a
register one row writes and the other leaves compared with its old value —
an unrelated register's — whose squared distance ships as `rf_wo_free`. The
result is symmetrised. Every placement is enumerated up to 4 positions (24 at
K = 2); beyond that only the canonical placement ships, and a pair whose
canonical orders do not correspond is compared at non-corresponding inputs
(changing one immediate by one reorders the canonical inputs in 1.0–5.8% of
pairs at len 2–8, EXPERIMENT_LOG, "The register frame", finding 43).

At each state two corresponding values' wrap-around difference d (the shorter
way round mod 2³², exact in integers) becomes
log1p(log1p(d)) / log1p(log1p(max_dist)), and a register's distance is the
mean over the states (`datagen.knownbits.column_distance`; on the GPU,
`compressor.train._column_distance`). The nested logarithm spreads small differences and
saturates large ones: a difference of 1 is 0.17, of 10³ 0.66, of 10⁶ 0.86.
`max_dist` is the largest difference the two columns could ever have, from the
bits each never changes across a fixed family of 1,024 structured states
(`bound_states`, `observed_bits`), so it is a property of the behaviour: two
comparisons, which only ever set bit 0, are at most 1 apart and their distance
is the fraction of states where they disagree; two full-range values are at
most 2³¹ apart. A bit that varies only off the family is read as constant.

What remains between the target and d\*: the 64 witness states, so two
functions that differ only off them read 0 (`SLTI x,k` against
`SLTI x,k+1`); the 1,024 bound states; the rename beyond 4 positions; and the
written-only registers' distance from their old values, measured at the
canonical placement only. `probes/target_vs_ideal.py` measures the target
against d\* (EXPERIMENT_LOG, "The register frame", finding 52).

The pairwise term pulls together only the equivalent pairs a batch holds,
and a naturally drawn batch almost never holds one: two spellings of one
function rarely meet, and the term cannot make them coincide by triangulation
through the rows they do meet, because it leaves its distortion on far pairs.
Feeding it **partner pairs** — two spellings of one function placed in the
batch side by side — collapses exactly the families the pairs are drawn
from, and a collapse lapses when its pairs leave the mix (EXPERIMENT_LOG,
"The register frame", findings 47–50, 53 and 56). Collapse is therefore not
trained by pairing, but by the behaviour anchor below. The pair generators
remain as the probes' and tests' fixtures for building equivalent pairs: for
single instructions, a curated list of equivalence classes (`MANIFEST`)
merged into groups by the function computed (`datagen.generate.PARTNER_GROUPS`);
for chunks, one rewrite — a commutative swap, a respelling within such a
group, a fold of two literals, a cancelling pair, a reassociation, or a
same-value write against its absence — embedded in random context whose
registers it reads half the time (`sample_chunk_partner_pair`), each checked
on the emulator (`datagen/tests/test_generate.py`).

**The behaviour anchor: an absolute target with no pairing.** A pairwise term
pulls together only the equivalent pairs a batch holds, so collapse reaches
the families the pairs are drawn from and no further (EXPERIMENT_LOG, "The
register frame", findings 53 and 56). Each essence is therefore pulled to
Φ(its behaviour), by the squared chord between the two unit vectors
(`anchor_loss`). Φ (`BehaviourAnchor`, `compressor/model.py`) is a learned
function of the importance-weighted mean, over 256 anchor states drawn fresh
for each row, of a learned encoding of how each state's outputs relate to
its inputs: each output's bits and, per (output, input), their XOR, their
difference and their bit-offset agreement (`relational_features`). The
states come from a proposal that puts half of them near the row's
comparison thresholds, each weighted by p/q under a closed-form input
distribution p (`datagen/anchor_states.py`), and the mean is normalized by
the weights' sum. p is exchangeable across input positions, so Φ reads the
canonical placement alone, and its expectation depends only on the function:
equivalent chunks share one target in expectation whether or not a batch
pairs them, with a bias of order one over the number of states on rows whose
states were aimed.

Φ's noise falls as one over the square root of its states (at T2, a draw
sits 0.12 from Φ's own mean at 64 states and 0.06 at 256), and the essence,
a deterministic function, can only land on Φ's mean, so the state count is
the resolution of the anchor's target. A record at one fixed set of states
would have no noise but would define identity by that sample: two functions
that agree on it share a target, and a comparison's threshold becomes a
staircase (EXPERIMENT_LOG, "The behaviour anchor", finding 70).

The distance regression acts on Φ, in two means added together. The pairs of
a batch's rows are nearly all far apart and set Φ's long-range scale. Its
short range is set by **neighbours**: each row brings 16 near copies only Φ
sees, one operand of one instruction changed — an immediate moved by a
magnitude stratified over the octaves of 1..2047, some exact powers of two,
or a source register changed — recorded at the row's own states, so their
shared sampling noise cancels in the chord between them, and averaged apart
from the row pairs (`neighbour_edits`, `datagen/generate.py`;
`neighbour_distance_loss`). Their targets are computed in the generator at
the canonical placement (`datagen.compare.pair_distance`). A batch of
independent rows almost never holds two near functions, so without them
nothing sets how far apart Φ places near functions, and it places them too
close (findings 75 and 76). A comparison's threshold is never moved: near
thresholds read distance 0 at the 64 witness states in most batches, and as
neighbours they pull thresholds together.

The same evaluator that reads the essence also decodes Φ's point
(`value_pred_phi`), so the anchor's target is a point value prediction
accepts; a Φ held only to the distances places functions where the essence
cannot both land and stay decodable (findings 78 and 79). The essence
itself is shaped by the anchor and by value prediction alone.

The anchor constrains only spellings training shows. A uniform draw rarely
makes the operands equivalent spellings live at — a zero or ±1 immediate, a
shift of 0, 1 or 31, an x0 source, an operand read twice, a destination that
is a source — so the corpus gives a fraction of instructions one such operand
as unpaired rows (`degenerate`, `datagen.generate.degenerate_operands`),
naming no equivalence (EXPERIMENT_LOG, "The behaviour anchor", finding 64).
The same holds for chunk shapes: folds and cancellations need a later
instruction overwriting what an earlier one wrote, with its opcode and an
immediate related to its own, which independent draws almost never make, so
the same block ties a fraction of chunks that way (`degenerate_chunk`;
findings 66 and 67). Collapse then reaches compositions no training row
pairs, because every chunk the corpus shows carries an absolute target and
the op-cell learns from all of them what an instruction does to a
description.

An instruction described as a linear operator on a learned value embedding
would make composition a matrix product and carry folds to pairs never
shown, but no compact embedding makes the ALU linear: addition alone acts
linearly on 2 dimensions and bitwise operations alone on 32, but an
embedding on which both act as matrices and which tells every value apart
needs 2³¹ (EXPERIMENT_LOG, "The behaviour anchor", findings 62 and 63).
The anchor keeps the property that mattered, a description fixed by the
function, without the linearity.

A same-or-different objective cannot state the grading. InfoNCE pulls each row
toward its equivalents and pushes it from everything else with no notion of
how far, and pushes closest pairs hardest; at T1 it collapses equivalents and
drives every inequivalent pair toward orthogonal (EXPERIMENT_LOG, "The
register frame", finding 41).

The essence carries no immediate head, no readout trained to reproduce the
immediate as written. Such a head pins the essence to how an instruction is
spelled, which collapse requires it not to encode: two equivalent spellings
with different immediates cannot share a point a linear readout decodes into
two codes. The distance term places immediates instead, by how much they
change the output.

One limit is built into averaging over states. Two functions that disagree
only on a vanishing set of inputs — `SLTI x,600` and `SLTI x,601`, which differ
only at x = 600 — read distance 0 when no witness state lands there, and the
term pulls them together. Placing them close is correct for a smooth space;
what keeps them distinguishable is value prediction, which needs training
anchors that reach the inputs where they differ — the aimed anchor states
(see "Training"). A floor on the distance of pairs known to differ would hold
them apart instead, but it needs either a label saying which pairs are
equivalent, which means enumerating the equivalences, or a disagreement found
at boundary states, which does not scale past one instruction.

### What is built in for good, and what is built in for now

The principle is: build in what cannot be learned, learn the rest. Two things
are built in for good. The **register symmetry** — a rename is a non-abelian
permutation and no flat vector can be trained to respect it (above), so the
state is register-indexed and reads and writes are one-hot operations. And the
**dataflow graph itself** — which instruction reads which slot in which role —
because it is the lower tier's emitted binding, and consuming it as given is
the tier contract.

Two things are built in for now, as exact structural rules: the **liveness
pass** that prunes dead instructions before the leaves are coloured, and the
**colouring** that gives each leaf its identity. Neither knows anything about
any operation: every operation's two read roles are ordered, and the encoder
is told nothing about which operations commute — a commutative swap is the
op-cell's to learn, and only a pressure toward fewer distinctions (the
collapse objective) can teach it; value prediction alone does not, since it
is satisfied by any description the evaluator can read. Both rules have a
learned form, and together it is one mechanism: a short message pass over the
same dataflow graph, from the final writers back to the leaves, each message
built from the reader's content and its role. Liveness is then the direction
of the pass — a dead instruction is never reached, so it contributes to no
leaf. The colour is the leaf's learned embedding; Weisfeiler–Lehman colouring
is what such a pass computes, with the aggregation learned instead of hashed.
The state machine is the bottom-up half of the same pass; the learned
pre-pass is its top-down half, and with it nothing in the encoder depends on
the order the instructions were written in.

The exact rules are a deliberate simplification, so that a failure of the
register frame cannot be confused with a pass that has not yet learned
liveness or symmetry. They also give the learned pass a reference to be
checked against before it replaces them.

### Open problems (additive over the equivariance skeleton)

Each is additive over the skeleton "register-indexed state; the 32
general-purpose (GP) registers are the permutable slots":

- **PC / branches.** PC is not an independent output of a chunk: two chunks
  with identical externally visible register inputs and outputs are equivalent
  whatever their instruction count or final PC, so straight-line advance never
  enters the essence. What a taken branch contributes is open. `pc_writes` is
  read from the invariant essence, with `n_regs = 32` (GP only); if a PC effect
  is ever represented, the clean extension is a non-renameable PC slot
  (renaming permutes only the 32 GP slots).
- **Memory (loads/stores).** Modelled as another non-renameable slot;
  structurally clean, but whether the essence can capture value-dependent
  memory dataflow / aliasing is genuinely unproven — the real expressiveness
  risk. Out of scope: `precompute_chunk` raises on memory ops, so a chunk
  containing one ships tokens but no value-prediction or distance target.
- **Validity / parse.** The equivariant intake needs a *valid parse*, so
  validity moves from a learned magnitude toward a parse-level gate. How an
  equivariant T1 integrates with the streaming shift-reduce parser (which
  proposes possibly-invalid windows) is unresolved.
- **Capacity.** The permutation realization is an exact faithful
  representation of S_n, so non-abelianness is handled — but whether a given
  `d` has room for rich binding + essence is empirical.

---

## Training

### Loss terms

T1 and T2 train one **behavioral loss set** (`train_compressor`,
`compressor/train.py`) — T1 is the single-instruction special case — with the
behavioral distance term on Φ and the behaviour anchor at both tiers. Every target is read
off execution and dataflow; there is no cross-entropy head on the syntax and
no loss toward a hand-written equivalence label. The weights: value
prediction (on the essence and on Φ), the distance term and the anchor 1.0,
the validity and binding losses 0.1 each.

**Magnitude / validity loss.** Soft `(‖v‖ − is_valid)²` on the essence:
‖v‖→1 for a valid thought (one complete instruction at T1; a well-formed
chunk at T2), →0 otherwise. The output is not normalized; magnitude carries
validity, direction carries semantics, and every other consumer of the
essence reads its unit-normalized direction. Training *toward* the unit
sphere with this soft loss, rather than projecting *onto* it, keeps validity
readable from the vector (EXPERIMENT_LOG, phase 10).

**Behavioral binding losses** (the binding heads read the equivariant
per-slot state `T`, one score per register slot; `pc_writes` reads the
invariant essence):
- `live_in` / `live_out`: BCE on which registers are read / written.
- `pc_writes`: BCE on whether the chunk writes PC.
- `in_slot` / `out_slot`: the inputs in first-read order and the outputs in
  final-write order, as ListMLE (Plackett–Luce) over per-register scalar
  score heads (argsort to decode; duplicate-free).

**Value prediction, read from the essence, as a set.** Per-anchor, per-bit
binary cross-entropy (BCE) (plus a bounded smooth-magnitude term): from the
unit-normalized essence and, for each of the chunk's inputs, its value at its
own register (as 32 bits + a smooth scalar) and its colour, predict every
register the chunk writes, the predictions matched to the outputs by the
assignment of least loss (`vp_loss`; see "Value prediction reads the
essence"). The inputs are listed in canonical role order (`datagen/roles.py`,
shipped as `in_roles`), so two equivalent chunks of different dataflow shapes
present corresponding inputs at the same positions, which the graph's colour
order does not (finding 43); interchangeable inputs tie on role and are
ordered by the encoder's colour, every operand role ordered, never by register
number (EXPERIMENT_LOG, "The register frame", finding 40). Anchor states are
drawn afresh for every chunk (below).

**What vp measures.** The evaluator is fed raw value *bits*, not
log-compressed scalars. What it measures is the essence composed with the
evaluator's ability to EVALUATE the function it carries — a slot describes a
function rather than holding a value (above) — so a function carried
perfectly can still score badly when applying it needs carry propagation.
Driving vp to zero is therefore a demand on the pair, and faithfulness, the
property the next tier consumes, is the weaker half of it (METRICS.md
states what it certifies and how to measure the halves apart). vp's gradient
reaches every written slot through the pool, and the essence's magnitude is
shaped only by the validity loss: the evaluator reads its direction.

**Every output is predicted from the essence, none from another's
prediction, and that is deliberate.** An output whose value depends on another
output's gets no access to the other's prediction — a chunk computing `r4 =
x+1042; r7 = r4+4` must produce `x+1046` for `r7` from the essence and the
chunk's inputs.

Chaining them is architecturally possible — the output slots have a defined SSA
write order and the dataflow is a DAG, so the iteration would be over the output
structure rather than over the essence, which has no sequence axis. It is
rejected on the TIER CONTRACT. T_(n+1) receives only what T_n emitted, so a
composite that exists solely as something an iterative head can reconstruct is
not available to the next tier, which then faces the identical problem one level
up. vp's justification is that it proxies what the next tier can recover, so a
chained head would raise the score while leaving the representation as
deficient for the consumer that matters. The composite has to be in the essence,
not in the readout's control flow.

Collapse and vp are both load-bearing — a vp gain that separates equivalent
chunks is a regression, not a win.

**Behavioral distance and the anchor.** An MSE between two points' chord and
√(2d), d their behavioral distance at shared witness states, on Φ's points:
every two rows of a batch, and each row against its neighbours, averaged
apart. The anchor pulls each essence onto its Φ, and is what makes equivalent
spellings collapse: value prediction alone is satisfied by any essence the
evaluator can read (see "Collapse").

**The anchor states are drawn afresh for every chunk, with structure, placed
on the chunk's own input registers, and they decide no labels.** With
one fixed set the evaluator is fed the same few input values for every row, so
it can store each instruction shape's answers at those points instead of
evaluating the described function, and it does: heads exact at a fixed set
fail at anchors they never saw (EXPERIMENT_LOG, finding 32). A fresh draw per
chunk makes storing impossible, so a correct prediction can only come from
evaluating. What trains the evaluator is how many distinct input values a step
sees, so a draw per row needs far fewer anchors per row than one shared set
per batch does, at a fraction of the step time (finding 33).

Uniform 32-bit values are poor witnesses: a comparison against a 12-bit
immediate is constant over them, two registers almost never hold equal values,
and a sum almost never carries through all 32 bits. Each register of a draw is
therefore taken from a mixture of zeros, small and mid-range values, boundary
values, powers of two and uniform values, and some positions copy a
lower-numbered one exactly, to within a few units, or negated
(`draw_anchor_states`). The draw's position i+1 is then placed on the chunk's
i-th input register (`precompute_chunk`), so the copies are what make two of a
chunk's inputs equal, adjacent or opposite; the chunk executes on that
register file as it is.

**A fraction of each row's states are aimed at the chunk's own boundaries**
(`datagen/aim.py`; the fraction is set by the corpus config), because a
structured draw still reaches them only by chance. A boundary is a dataflow
node and two values on either side of where an output changes: a comparison's threshold (`SLTI x,k` at k−1 and k, `SLT a,b` at
a = b−1 and a = b), the same threshold straddled again at a distance drawn
log-uniformly up to 2¹¹, a computed operand's wrap-around point, and an add
whose result crosses a power of two, where it carries through every lower bit.
Each boundary takes a pair of states. A boundary on a computed value is moved
to an input register by walking the dataflow back through operations that can
be solved for one operand — `ADD`, `ADDI`, `SUB`, `XOR`, `XORI` — with the
other operand held at its value in that state. Every aimed state is executed
and kept only if the node takes the intended value, so a wrong walk costs a
generic state and never a wrong target. The exact threshold alone is not
enough: the behavioral distance term places `SLTI k` and `SLTI k+256` close,
and a readout trained only at the step where the output flips misplaces the
threshold by hundreds (EXPERIMENT_LOG, "The register frame", finding 42).
The aim is a function of the chunk's structure, so a register rename aims the
same draw, and the held-out scoring set is never aimed.

The anchors decide no structural label. Which reads an instruction's outputs
depend on is decided once per instruction form at a fixed set of witness values
— every pair of 0, 1, -1 and one generic value, which agrees with several
thousand rich states on every ALU form. A label that depended on the draw would
flip from row to row (`SLTIU x4,x5,40` reads x5 only where some anchor puts a
value below 40 there), and the binding targets with it. The binding counts
every such read, a dead instruction's included, and every register the chunk
writes, including one rewritten with the value it held: `ADD x5,x5,x0` and
`ADDI x5,x5,1 ; ADDI x5,x5,-1` read and write x5, and `ADD x5,x6,x7 ; ADDI
x5,x8,1` has inputs x6, x7 and x8. The binding is the interface and says what
was read; the essence is what was computed, and there the dead instruction
leaves no trace (its write is overwritten, its reads are pruned from the
colouring), so dead code collapses by construction. What stays the essence's
to learn is every equivalence that needs the op-cell to compute: a value
cancelled across instructions keeps its input (`ADDI x6,x5,1 ; SUB x7,x6,x5`
makes x7 the constant 1 and still describes a subtraction), and a same-value
write is a description of the identity that only the op-cell can make equal to
nothing.

**Emergent equivalence.** With the behavioral targets alone, every
equivalence that leaves the chunk's live dataflow graph unchanged — a register
rename, a reordering of independent instructions, a dead instruction —
collapses by construction (see "GVN"), and the scorecards read it at zero.
Every equivalence the op-cell has to compute does not emerge: the targets give
both spellings one value, and value prediction is satisfied by any essence the
evaluator can read, so nothing in them pushes the two together
(EXPERIMENT_LOG, "The register frame", findings 38 and 39). The behaviour
anchor does. It is rename-invariant and acts only on the essence, which is
rename-invariant by construction; the binding lives in the per-register
state and the anchor never reads it. A rename-invariant target on
a vector that also carried the binding would weld apart the binding
distinctions an equivariant representation keeps recoverable, which is why an
encoder whose output is one flat vector cannot use one (EXPERIMENT_LOG,
phases 12–13).

Objectives rejected for this encoder — collapse losses on flat vectors,
additive rename equivariance, projection onto the unit sphere, syntactic
cross-entropy heads, an immediate-reproduction head, InfoNCE — are recorded
with their evidence in EXPERIMENT_LOG.

### Training data volume

Effectively unlimited. Each training step can generate fresh random
sequences, execute them, and apply transformations on the fly. No
fixed dataset — the generator IS the dataset.

---

## Evaluation Plan

### 1. Equivalence collapse (basic correctness)

Do provably equivalent sequences compress to the same point?
- Register renaming equivalences
- Reorderings of independent instructions
- Commutative operand swaps
- Strength reduction equivalences

Metric: cosine similarity between equivalence pair compressed points.
Target: > 0.99.

### 2. Distance preservation (smoothness)

Is compressed distance monotonically related to execution distance?
- Generate sequences with controlled state distances (1 register
  different, 2 registers, 5 registers, etc.)
- Measure compressed distance vs state distance

Metric: Spearman rank correlation between compressed distance and
execution distance. Plot the relationship. Target: strong monotonic
correlation with smooth curve, no discontinuities.

This is the primary geometric measurement and the core publishable
result.

### 3. Factored structure

Are independent aspects of computation encoded on independent axes?
- Generate pairs that differ only in one register's value
- Measure the direction of T(S) - T(S') for different registers
- Directions for independent registers should be approximately
  orthogonal

Metric: cosine similarity between difference vectors for independent
register modifications. Target: near zero (orthogonal).

### 4. Interpolation coherence

Do interpolated compressed points correspond to semantically
intermediate computations?
- Take S1 (adds 10 to x5) and S2 (adds 20 to x5)
- Interpolate: T_mid = 0.5 * T(S1) + 0.5 * T(S2)
- Find nearest training point to T_mid
- Check if its execution result is intermediate (adds ~15 to x5)

This is the hardest test and the most novel measurement. Success here
demonstrates that the compressed space has meaningful geometry between
known points, not just at known points.

### 5. Search-based decoding (thinking)

Given a compressed point, can search-based decoding find an
execution-equivalent sequence?
- Compress sequence S to T(S)
- Run search: a conditioned proposer generates candidates, the
  compressor scores by proximity to T(S)
- Execute the best candidate sequence
- Compare output state to S's output state

Metric: fraction of trials where the decoded sequence is execution-
equivalent (identical output state). Secondary metric: mean state
distance when not exactly equivalent.

This tests the full theory: deterministic compression, search-based
inversion, free verification.

### 6. Cross-transformation generalization

Does the compressor correctly handle transformation types not seen
during training?
- Train with no equivalent pair of any kind (see "Collapse")
- Evaluate collapse on every equivalence class
- If the compressor maps unseen equivalence types to the same point,
  it has learned execution semantics, not transformation patterns.

---

## What This Proves (and Doesn't)

### Proves

- Learned compression can produce vector spaces with smooth, factored,
  interpolable geometry.
- Semantic equivalence can be defined via deterministic compression and
  verified for free.
- Search-based decoding can invert the compression to recover
  semantically equivalent sequences.
- The hierarchy of compression levels provides coarse-to-fine search
  guidance.

### Doesn't prove

- That the same framework works for natural language (where semantics
  are fuzzy, equivalence is approximate, and distance is subjective).
- That the geometric properties scale to large programs or complex
  instruction sequences.
- That the compressor generalizes to unseen computational patterns
  beyond the training distribution.

The RISC-V testbed validates the theoretical framework on a domain
with exact measurement. Natural language is the motivating target, and
success on RISC-V provides evidence and methodology — but not proof —
that the framework transfers.

---

## Publication Framing

"We demonstrate that learned compression of instruction sequences
produces vector spaces with smooth, factored geometry where execution-
state distance is preserved, provable equivalence classes are correctly
collapsed, and search-based decompression recovers semantically
equivalent programs. We propose this as a framework for semantic
compression more broadly, with natural language as the motivating
long-term target."

The contribution is:
1. The theoretical framework (compression defines meaning, thinking
   is search, verification is free)
2. A domain with exact measurement enabling rigorous geometric
   evaluation
3. Empirical demonstration of smooth, factored, interpolable geometry
   in the compressed space
4. Demonstration of search-based verified decompression

The RISC-V domain gives exact measurements that natural language
cannot. This makes the geometric claims rigorous rather than
approximate.

---

## Prior Work and Differentiation

The binary code similarity detection (BCSD) literature is large.
Key differentiations:

- **BCSD asks "are these similar?"** We ask "does the compressed space
  have smooth, factored geometry?" Different question entirely.
- **BCSD uses binary equivalence labels.** We use continuous execution-
  state distance as a graded training signal. Nobody does this.
- **BCSD evaluates on AUC/recall for similarity tasks.** We evaluate
  on interpolation coherence, factored structure, distance preservation,
  and search-based verified inversion. Nobody measures these.
- **Ex2Vec (2025) is closest.** They pre-train by simulating execution,
  learning instruction effects on register states. But their goal is
  better similarity detection, not geometric property investigation or
  search-based decoding.

The framing must be clear: this is not a code analysis tool. It is an
investigation of whether deterministic compression can produce meaning-
spaces with properties that enable verified search-based reconstruction.
RISC-V is the measurement instrument, not the application.
