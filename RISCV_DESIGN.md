# RISC-V Thought Compression Testbed: the design

This document describes how the testbed is built and why. It assumes the
reader has read README.md and WHAT_IS_A_THOUGHT.md: what a thought, a tier,
an essence and a binding are, and why equivalent inputs must compress to one
point. It introduces everything specific to RISC-V and to this design as it
goes.

## Purpose

The testbed checks the theory of WHAT_IS_A_THOUGHT.md on a domain where
meaning can be measured exactly: short programs. Two programs mean the same
thing exactly when running them gives the same result, and how differently
two programs behave can be measured by running them. Natural language offers
neither, which is what made an earlier attempt on language impossible to
evaluate (TRANSFERABLE_LESSONS.md).

It is not a code-analysis tool. It studies whether learned compression
produces a space with the geometry the theory needs — equivalent programs at
one point, similar programs near each other — and, later, whether search can
turn a point back into a program.

---

## RISC-V in brief

RISC-V is an open instruction set: the list of operations a processor
executes and how each is written. The testbed uses its smallest standard
part, **RV32I**, the 32-bit base integer instructions — about forty of them.

A RISC-V processor holds 32 **registers**, `x0` to `x31`, each a 32-bit
value. `x0` is special: it always reads as zero, and writing it does
nothing. An **instruction** names an operation — its **opcode**, such as
`ADD` or `XORI` — and its operands: up to two **source registers** it reads,
one **destination register** it writes, and, for some opcodes, an
**immediate**, a constant written into the instruction itself (12 bits for
most). `ADD x5, x3, x7` sets `x5` to `x3 + x7`; `ADDI x5, x3, 42` sets `x5`
to `x3 + 42`. Besides the registers, the machine state includes memory and
the **program counter (PC)**, the address of the next instruction to run.
Loads and stores move values between registers and memory; branches and
jumps change the PC.

The testbed works with the arithmetic and logic instructions that read
registers and immediates and write a register (the **ALU** instructions):
`ADD` and `SUB`; the bitwise `AND`, `OR` and `XOR`; the shifts `SLL`, `SRL`
and `SRA` (left, right, and right keeping the sign); and the comparisons
`SLT` and `SLTU`, which write 1 if the first operand is less than the second
(as signed or as unsigned numbers) and 0 otherwise. Each has a form taking an
immediate as its second operand, named with an `I` (`ADDI`, `SLLI`, `SLTI`,
`SLTIU`, ...); `SUB` has none. Memory and
control flow are open problems (below). RV32I writes each instruction in one
of a few fixed **formats** that say which fields it has; the longest takes
nine tokens in this project's tokenizer.

Why RISC-V suits the experiment:

- **Small and regular.** Few instructions, every one the same length, and no
  hidden state such as a flags register (bits a processor sets as a side
  effect of an operation).
- **Exact meaning.** Every instruction's effect on the machine state is
  fully specified, so two instruction sequences are equivalent exactly when
  they leave the same state from every starting state. That can be tested by
  running them and proved for short sequences.
- **Exact distance.** How differently two sequences behave is the difference
  in the states they leave from the same starting states; the distance this
  design trains on is defined in "Collapse", below.
- **Unlimited data.** Random instruction sequences can be generated and run
  without end, so every training example can be fresh.
- **Validity is cheap to check.** Whether a token sequence is a legal
  instruction (a real opcode, real registers, an immediate in range) can be
  checked directly, which later gives search-based decoding a free filter.

---

## Units, equivalence and distance

The tiers of README.md compress these units:

- **T1**: one instruction.
- **T2**: a **chunk**, a short run of consecutive instructions. The chunk
  length is a setting of the training data; the data generator can also end a
  chunk at a branch or a memory instruction, but chunks holding those are not
  yet given training targets (see "Open problems").
- **T3**: a sequence of T2 chunks; not yet defined further.

These unit choices are benchmarks for the method, not claims about what a
thought is (WHAT_IS_A_THOUGHT.md, "Method vs. Cognition").

**Equivalence.** Two chunks are equivalent when they compute the same
function from the registers they read to the registers they leave changed —
whatever their instruction order or count, or how many instructions they
spend writing a value a register already held. The PC is not an output of
its own. Ways to write one function differently, each a kind of paraphrase:

- **Register renaming**: use `x7` wherever another chunk uses `x5`.
- **Reordering** instructions that do not depend on each other.
- **Dead code**: an instruction whose result is overwritten before anything
  reads it, or one that writes `x0`.
- **Respelling**: another opcode for the same function —
  `SLLI x5, x3, 1` (shift left by one) ↔ `ADD x5, x3, x3`.
- **Commutative swaps**: `ADD x5, x3, x7` ↔ `ADD x5, x7, x3`.
- **Folds, cancellations and reassociations**: `ADDI x5, x3, 500 ;
  ADDI x5, x5, 500` ↔ `ADDI x5, x3, 1000`, and their kin.
- **Same-value writes**: `ADDI x5, x5, 0` against its absence.

All of them must compress to one point. The first three come out equal by
how the encoder is built; the rest must be trained (see "Value numbering"
and "Collapse").

**Distance.** Changing one detail — `ADDI x5, x0, 42` → `ADDI x5, x0, 43`,
or `ADD` → `SUB` — gives a **near-miss**: a chunk that looks almost the same
but computes something different, whose outputs differ from the original's by
a measurable amount, its **behavioral distance**. The space is meant to be
graded by it: near functions near, far functions far.

---

## Tokenization

Each instruction becomes one token per field (`tokenizer/`): an opcode token,
a token per register, and the immediate spelled as hexadecimal digits, with a
`NEG` token before a negative one. `ADD x5, x3, x7` → `[ADD] [X5] [X3] [X7]`;
`ADDI x5, x3, 42` → `[ADDI] [X5] [X3] [H0] [H2] [HA]`.

Field-level tokens hand the model the instruction's boundaries, field types
and opcode for free — there is no reason to make it learn what the
instruction set already defines. Digit-level immediates make numerically
close constants share structure, where one token per value would make every
constant an unrelated symbol.

---

## Data

Training data is generated on the fly by `datagen`: random chunks are drawn,
analyzed and run, and each becomes a training example with its targets. The
generator writes batches to standard output in the project's binary format
(RVT), and the trainer reads them from standard input, so the generator can
run on another machine. Chunks are run by evaluating their dataflow graph (which value feeds which instruction; below)
over many input states at once — in Rust (`datagen/native/`), with a NumPy
version of the same computation as the reference — and both are tested
against this project's own RV32I emulator (`emulator/`). The commands and the
format are in the `datagen` skill.

An **input state** is a full set of starting register values; a chunk's
targets are read off the results of running it at many of them. Three sets
serve three purposes: a few states drawn fresh for each chunk give value
prediction its targets (8 per chunk in the configurations used so far; see
"Input states"); 64 **witness states** shared by every chunk of a batch give
the behavioral distance (see "Collapse"); and 256 states drawn fresh for each
chunk feed the behaviour anchor (see "The behaviour anchor").

---

## The encoder

Every tier uses the same encoder. Its evidence is in EXPERIMENT_LOG, phases
14–17; this section gives the reasons for its shape.

### What it must be invariant to: register names

`ADD x5, x3, x4` and `ADD x9, x1, x2` compute the same function with
different register names. The essence must say only *what* is computed; the
binding must carry *which registers* play which role. Register naming is the
thing the essence must ignore and the binding must keep.

### Why a rename cannot be learned as a vector offset

A tempting design is to learn, for each renaming, a vector to add to the
representation. It cannot work. Swapping two registers twice gives back the
original chunk. If a swap added a vector `v`, doing it twice would add `2v`,
which must then be zero, so `v` is zero. Every renaming is a sequence of
swaps, so every offset would be zero: no renaming could be represented at
all. This is a fact about renaming, not a training difficulty, and a model
trained to represent renames as offsets learns offsets no more consistent
than random ones (EXPERIMENT_LOG, phase 13).

What does work is to give the representation one slot per register and let
a renaming *reorder the slots*. Reordering never changes a vector's length,
so it also leaves validity, which the essence carries as its length
(WHAT_IS_A_THOUGHT.md, "Not Every Point Is a Thought"), untouched.

### The dataflow graph

A chunk's **dataflow graph** has a node for every value it computes and an
edge from each value to every instruction that reads it. Written in **static
single assignment (SSA)** form — every computed value gets its own id, and
every read points at the id that produced it — a register's name appears in
only two places: the chunk's **input leaves** (registers read before the
chunk writes them) and its **outputs** (which register holds each final
value). Everything in between refers to values by id. So a rename changes
only the edges of the graph, never its interior: the interior is what the
essence should describe, and the edges are the binding.

An instruction is **dead** when its result is overwritten before anything
reads it; a backward pass from the instructions that write the chunk's final
values finds the live ones. The **live dataflow graph** is the graph with
dead instructions removed.

### The register-state machine

The encoder (`RegisterStateMachine`, `compressor/model.py`) runs over the
chunk like a processor, but on descriptions instead of values:

- Its **state** is one vector per register, a **slot**.
- Before the first instruction, each input slot is seeded with a
  description of the input's place in the dataflow graph, its **colour**
  (below).
- For each instruction in order, it **reads** the slots of the source
  registers, passes them with the instruction's content (its opcode and
  immediate) through a shared network, the **op-cell**, and **writes** the
  result to the destination slot.
- The **essence** is pooled from the slots the chunk wrote, by attention:
  each of several *heads* (`n_pool_heads`) has a learned query vector, scores
  every slot against it, and takes the score-weighted sum of the slots'
  projected values; the heads' results are concatenated. A slot never written
  enters the pool as one constant, so only how many slots were written
  reaches the essence from them. The essence holds nothing about which
  register anything is in or in what order things happened.
- The **binding** is read from the final state by small heads, one score per
  register slot (see "Training").

Reads and writes select slots by register number with one-hot vectors, and
no learned parameter belongs to any particular register. So renaming the
registers reorders the slots and changes nothing else: the binding is
reordered with them and the pooled essence is unchanged — exactly, before
any training. Anything added to the slots must be placed through the same
one-hot selection, or that guarantee stops holding.

**A slot describes a function; it does not hold a value.** The encoder never
sees a register's contents. Its per-instruction input is the opcode and
immediate, and the dataflow says which slots are read and written. A slot's
state is therefore a description of the computation that produced it, and a
consumer that needs values — the evaluator (see "Value prediction") — is
given the input values separately and must apply the described function to
them.

**Each slot has three groups of channels**, all placed through the one-hot
selection: **value channels**, the description the op-cell threads from
instruction to instruction; **event channels**, which accumulate each read
and write with a timestamp, so the binding heads can recover which registers
were read and written and in what order; and the slot's **colour**. The
value channels and each written slot's own colour reach the pool. A written
slot's colour is nonzero exactly when the chunk overwrote a register it
reads, which is what tells an in-place update (`x7 = x7 + 1`) from a copy
(`x8 = x7 + 1`) — a difference the behaviour depends on (see "Collapse").

**The pool's capacity per slot.** With `k` heads concatenated, each head
contributes `1/k` of the essence. If all heads shared one value projection,
any one slot could reach the essence only through that narrow slice; each
head therefore has its own full-width value projection, as in standard
multi-head attention. The difference matters for the field with the most
information: an opcode fits through a narrow channel, a 12-bit immediate
does not (EXPERIMENT_LOG, finding 16).

**Operand order is the op-cell's alone.** The op-cell sees the opcode and both
operands together, so it can use their order for `SUB` or a comparison and
learn to ignore it for `ADD`, `AND`, `OR` and `XOR`. Nothing else in the
encoder is told which operations commute; collapsing commutative swaps is
learned (see "Collapse").

**Folding immediates serves evaluation too.** When an instruction reads
another instruction's result, its description combines two operations that
each carry an immediate. If the encoder keeps the two immediates separate
rather than learning to describe their combined effect, the evaluator (see
"Value prediction") must decode each one and combine them itself, which it
cannot do in one pass through its layers; a wider state does not substitute
for the fold (EXPERIMENT_LOG, findings 17 and 21). So the fold the collapse
objective asks for (see "Collapse") also serves evaluation.

### The colour of an input

Each input slot must be seeded before the first instruction reads it, and
the seed has four requirements. It must make inputs **distinguishable** where
the function treats them differently, so `ADD x2, x3, x4` stays apart from
`ADD x2, x3, x3`. It must carry **no identity of its own**: a learned vector
per register would have to be the same for every register to survive
renaming, which makes it useless. It must be **deterministic**: a random tag
drawn per chunk — a common trick in learning on graphs — would make the same
chunk compress to a slightly different point each time, contradicting the
theory's deterministic compressor (EXPERIMENT_LOG, phase 14). And it must
not depend on **the order the instructions are written in**, or two chunks
computing one function in different orders would be seeded differently.

The **colour** meets all four. It is computed from the live dataflow graph by
**Weisfeiler–Lehman colouring**, a standard way of labelling a graph's nodes
by their position in it: every node starts with the same label, and each
round replaces a node's label with a combination of its own and its
neighbours' labels, for a fixed number of rounds (eight). Two nodes end with
the same colour when nothing in the graph's shape tells them apart. Here each
read records which operand position (first or second) it fills, so the two
inputs of `ADD x5, x1, x2` get different colours: the encoder is not told that
`ADD` commutes. An input read twice by one instruction gets a different
colour from one read once, so `x + x` and `x + y` stay apart. The encoder
computes the same rounds with vectors, combining labels through fixed random
matrices (`RegisterStateMachine._prepass`); `datagen/signature.py` computes
them with strings, as the reference.

Because the colour depends only on the live graph, reordering independent
instructions or inserting a dead one leaves every colour unchanged, so the
essences of such pairs are bit-identical even in an untrained model. The
colouring is a fixed rule standing in for a learned one (see "What is built
in for good, and what is built in for now").

Neither the colour seed nor the pool over written slots is configurable:
every tier uses them and the code has no alternative path.

### The tier contract

**Each tier consumes only what the tier below emitted, never raw tokens.**
Every tier emits a pair: the essence, a vector, and the binding, which says
which outside register feeds which operation and which register receives
which result. The binding is a graph; the heads emit it as two
ordered lists — the inputs in the order they are first read and the outputs
in the order they are last written. Across a tier boundary the essence
passes as a vector and the binding as register indices.

- **T1** runs the state machine over one instruction; its per-instruction
  content is the instruction's opcode and immediate tokens, embedded by a
  small transformer (`TokenEmbedder`), with the register tokens removed —
  registers reach the encoder only through the wiring.
- **T2** runs the same state machine over the chunk; its per-instruction
  content is the **frozen** (trained, then no longer updated) T1's essence
  for that instruction, and which registers each instruction reads and
  writes comes from the frozen T1's predicted binding. If T2 re-read the
  instructions itself, it would bypass T1 and the experiment would test
  nothing about tiers.

T1 is the same machine as T2 run on one instruction; the tiers differ only in
what supplies content and in their sizes. The essence is 64 wide at T1 — a
single instruction carries about 30 bits — and 512 at T2. Too wide a space
invites shortcuts (TRANSFERABLE_LESSONS.md, lesson 6).

**The lower tier's losses are the contract.** A tier is frozen before the
next trains, so whatever its losses shaped is exactly what the next tier
gets. Two consequences: the binding losses weigh a tenth of value
prediction's, yet the binding is what the next tier wires itself from; and a
lower tier's own scores do not rank how useful its output is — T1s exact on
their own targets give T2s that differ by more than run-to-run spread
(EXPERIMENT_LOG, finding 25). The only real test of a tier's output is
training the tier above it.

### Value numbering (GVN): what comes out equal by construction

In compilers, **global value numbering (GVN)** assigns each computation a
number so that two computations get the same number exactly when they must
produce the same value. The essence is meant to be such a value number:
equal for chunks that compute the same thing, apart for those that do not.

What comes out equal **by construction**: a register rename (the slots
reorder), and everything that leaves the live dataflow graph unchanged —
reordering independent instructions, inserting a dead instruction, an
instruction writing `x0` beside live ones — because the colours and the
written descriptions depend on that graph alone and the pool reads only
written slots. What does **not**: every commutative swap (except swapping
two inputs that only that instruction reads, into a register neither of them
is — exchanging them is then just a rename of the two), and every
algebraic equivalence — identities, cancellations, folds. Those are the
essence's to learn, and inequivalent chunks must stay apart: the essence
describes behaviour, not spelling.

---

## Value prediction

**Value prediction (vp)** trains a network, the **evaluator**, to produce
each output register's value after the chunk from the essence and the
chunk's input values. The next tier receives the essence, so the essence is
what value prediction must grade: an evaluator handed each written slot's
own description instead recovers every value while leaving the essences of
unrelated chunks barely separated (EXPERIMENT_LOG, finding 38). So the
evaluator (`vp_loss`, `compressor/train.py`) is given the unit-length essence
and, for each of the chunk's inputs, its value and colour, and never an
output's own description.

**Inputs are listed in canonical role order.** The evaluator needs the
inputs in a fixed order, and neither register numbers nor the order
instructions are written in can provide one. The **canonical role order**
(`datagen/roles.py`) orders a chunk's inputs by what the function does with
each and by whether the chunk overwrites it, so two equivalent chunks of
different shapes list corresponding inputs in the same positions. Inputs the
function ignores are left out. How it is computed is in "Collapse".

**The outputs are a set, so the evaluator predicts a set.** A chunk with two
outputs pools two functions into one vector. Asking for one output at a time
needs a name for it free of register names and instruction order, and every
such name is an ordering of the outputs: the dataflow cannot supply one
(`ADD x3, x1, x2 ; SUB x4, x5, x6` maps onto itself by exchanging the two
instructions with their registers), and an ordering read from the outputs'
descriptions cannot be continuous — a small change that swaps two outputs'
ranks re-files both (EXPERIMENT_LOG, finding 58). So no output is named. The
evaluator predicts one value per possible output, and the predictions are
matched to the chunk's actual outputs by the assignment with the least loss
(`vp_assignment`: every assignment up to four outputs, greedy beyond). Not
told which inputs an output reads, the evaluator must work that out, so it
needs more training to reach the same accuracy (findings 60 and 61).

The evaluator's colours come from the wiring alone, so the only route an
output's function has to the evaluator is the essence; the scorecard probe
(`probes/frame_scorecard.py`; METRICS.md) checks this by handing each chunk's
evaluator another chunk's essence.

Value prediction is scored at a fixed set of input states that no training
step uses, the same for every model, so scores compare across models
(METRICS.md, "vp").

---

## Collapse: a behavioural space, and the essence placed on it

Two chunks that compute one function must land on one point, and two that
compute different functions must land as far apart as they behave
differently: `ADDI x, k` and `ADDI x, k+1` nearer each other than `ADDI x, k`
and `ADDI x, k+512`. The space is defined by **Φ**, a learned function of
what each chunk does (the **behaviour anchor**, below), and each essence is
pulled onto Φ's point for its chunk. Φ's points are spaced by a **distance
regression**: for every two chunks in a batch, the **chord** between their
unit-length points (the straight-line distance between them on the sphere)
is fitted by least squares to √(2d), where d is their behavioral distance
(`distance_loss`). That makes d the target cosine distance: equivalent
chunks coincide, chunks that behave entirely differently are perpendicular,
and no pair is asked to point in opposite directions, which would make one
the arithmetic opposite of the other. (Asking unrelated chunks to be
opposite cannot be met — no set of points on a sphere has an average chord
above √2 — and a loss on the cosine itself would lose its gradient where
points coincide; the chord keeps it.)

No arrangement of points meets every target, so the loss decides where the
leftover error goes. Meaning (distance 0) and smoothness (small differences
stay small) are both about near pairs, so the error belongs on far pairs:
each pair's error is weighted by 1 / (c + ε), c its target chord, as in
Sammon's stress (a standard weighting for fitting distances that favours the
small ones). ε is the chord of the smallest nonzero distance the target can
express, 0.073 (`DISTANCE_EPS`).

### The behaviour the distance measures

A chunk's behaviour is its effect on the registers, up to renaming: each
register's value after the chunk as a function of all the values before it.
A register the chunk leaves holding what it held is not an output, so
`ADDI x4, x3, 42 ; ADDI x7, x7, 0` is equivalent to `ADDI x4, x3, 42`, while
`ADDI x4, x3, 42 ; ADDI x8, x7, 0` is not — the copy destroys `x8`'s old
value. Which register an output lands in is binding; whether it lands on a
register the chunk also reads is behaviour, since every rename keeps it.
Smoothness then puts `x7 += 1` one small step from `x7 += 0`, which changes
nothing, and `x8 = x7 + 1` far from both. That is why the essence needs to
see, for each output, whether it overwrote one of the chunk's inputs (the
written slot's colour, above).

### The ideal distance and the trained target

The **ideal distance** d\*(A, B) is: over every renaming of B's registers
(`x0` fixed), take the root of the sum over registers of the squared
per-register distance between A's and B's results, each per-register distance
the average over input states of the difference measure below, and keep the
smallest. `datagen/ideal.py` computes it exactly, slowly. It is the reference
because it is zero exactly for equivalent chunks, depends on behaviour alone,
changes continuously when behaviour does, and matches the two chunks'
registers by whichever renaming makes them closest. A root-sum-square rather
than an average keeps it a property of behaviour: an average would divide by
a count of registers, so adding a register that never changes would move
every distance.

**The trained target** (`register_distance_targets`, `compressor/train.py`)
is tanh(d\*), computed over a fixed set of 64 **witness states** (input
states shared by every chunk of a batch, so two chunks are compared on equal
inputs) and with the search over renamings limited to what a batch can
carry:

- Each chunk's inputs are put in canonical role order. An input's
  *fingerprint* is the chunk's outputs, and its own register's value after
  the chunk, over a fixed family of states in which that input holds one
  value and every other input another; it depends only on the input's role
  and on whether the chunk overwrites it. Inputs are sorted by refining their
  fingerprints, alone and in pairs, until they separate (Weisfeiler–Lehman
  refinement again, now on fingerprints); where several remain tied, one is
  singled out by its colour and the refinement repeats.
- The inputs are then placed on 2K register positions for a chunk of K
  instructions, taking those columns of the witness states (whose registers
  are shuffled, so no position is special), and the chunk is run under every
  assignment of its inputs to positions — every one up to four positions
  (24 at K = 2), the canonical one alone beyond. The generator records each
  position's final value (the new one if the chunk wrote it, the placed one
  otherwise, so an unchanged register contributes nothing) and the final
  value of each register written but not read.
- Two chunks are compared with the first at its canonical placement and the
  second at every placement, keeping the cheapest; positions compare one to
  one, written-only registers by their cheapest matching, a register one
  chunk writes and the other does not compared with its old value. The result
  is made symmetric.

At each state, two corresponding values' wrap-around difference d (the
shorter way round modulo 2³²) becomes log1p(log1p(d)) / log1p(log1p(m)), and a
register's distance is the average over states
(`datagen.knownbits.column_distance`). The double logarithm spreads small
differences and flattens large ones: a difference of 1 gives 0.17, 1,000
gives 0.66, a million 0.86. m is the largest difference the two values could
ever have, worked out from the bits each value never changes across a fixed
family of 1,024 input states (`bound_states`) — a bit that is always 0 or
always 1 limits how far apart two values can get: two comparisons, which only ever produce
0 or 1, are at most 1 apart, so their distance is the fraction of states
where they disagree.

The target differs from d\* in four ways: it is measured at 64 witness
states, so two functions that differ only elsewhere read 0 (`SLTI x, k`
against `SLTI x, k+1`); the largest possible difference comes from 1,024
states; renamings are searched only up to four positions; and written-only
registers are compared at the canonical placement only.
`probes/target_vs_ideal.py` measures the target against d\* (EXPERIMENT_LOG,
finding 52).

### Why not train collapse with equivalent pairs

The distance regression can only pull together equivalent chunks that share
a batch, and random batches almost never hold two spellings of one function.
Placing **partner pairs** — two spellings of one function, side by side — in
each batch collapses exactly the families the pairs are drawn from, and the
collapse fades when they leave the mix (EXPERIMENT_LOG, findings 47–50, 53
and 56). Pairs built by one local edit in otherwise identical context may
also teach the edit rather than the function. Collapse is therefore trained
without pairs, by the behaviour anchor. The pair generators serve as
fixtures for the probes and tests (`datagen.generate.PARTNER_GROUPS`,
`sample_chunk_partner_pair`), each pair checked on the emulator.

### The behaviour anchor

Each essence is pulled to Φ of its chunk by the squared chord between the
two unit vectors (`anchor_loss`). **Φ** (`BehaviourAnchor`,
`compressor/model.py`) is a learned function of an average, over 256 input
states drawn fresh for each chunk, of a learned encoding of how each state's
outputs relate to its inputs: each output's bits, and for every (output,
input) pair their bitwise XOR, their difference, and how their bits agree
under each shift (`relational_features`; on the GPU, the fused kernels of
`compressor/phi_kernel.py` compute the same sum without storing each pair's
features). The states come from a fixed structured distribution over
register values (like value prediction's, see "Input states"). Where a chunk
compares an input against an immediate, half of them are instead drawn near
that threshold, from a second distribution, and each state is weighted by
how much likelier the structured distribution makes it than the second one
does (**importance weighting**, `datagen/anchor_states.py`), so the average
still estimates the expectation under the structured distribution. That distribution
treats every input position alike, so Φ needs only the canonical placement,
and its expectation depends only on the function: equivalent chunks share
one target whether or not any batch pairs them.

Φ is an estimate, so it has noise, which falls with the square root of its
number of states (measured in findings 78 and 80). The essence, being deterministic, can only land on Φ's average, so the state
count sets the anchor's resolution. A record at one fixed set of states
would have no noise but would define identity by that sample: two functions
agreeing on it would share a target, and a comparison's threshold would move
in steps (finding 70).

The distance regression acts on Φ, as two terms added together: one over
every pair of the batch's chunks, the other over each chunk and its
neighbours. The batch's pairs are nearly all far apart and set Φ's long-range
scale.
Its short range is set by **neighbours**: each chunk brings 16 near copies
that only Φ sees, each with one operand of one instruction changed — an
immediate moved by an amount spread over 1 to 2,047, some exact powers of
two, or a source register replaced — recorded at the chunk's own states, so
their shared sampling noise cancels between them (`neighbour_edits`,
`datagen/generate.py`; `neighbour_distance_loss`). Without them nothing in a
batch of unrelated chunks tells Φ how far apart near functions belong, and it
places them too close (findings 75 and 76). A neighbour never moves a
comparison's threshold: two comparisons with nearby thresholds usually read
distance 0 at the 64 witness states, so as neighbours they would be pulled
together although they differ.

The same evaluator that reads the essence also decodes Φ's point (`vp_loss`
on Φ, at value prediction's weight), so Φ's target is a point value
prediction can work from; a Φ held only to distances places functions where
the essence cannot both land and stay decodable (findings 78 and 79). The
essence itself is shaped by the anchor and by value prediction alone.

**The anchor constrains only what training shows.** Random instructions
rarely contain the operands where equivalent spellings live — a zero or ±1
immediate, a shift of 0, 1 or 31, an `x0` source, an operand read twice, a
destination that is also a source — so the generator gives a fraction of
instructions one such operand (`degenerate_operands`; finding 64), without
naming any equivalence. Likewise for chunks: folds and cancellations need a
later instruction overwriting an earlier one's result with a related opcode
and immediate, which independent draws almost never produce, so a fraction
of chunks are tied that way (`degenerate_chunk`; findings 66 and 67).
Collapse then reaches compositions no training example pairs, because every
chunk carries an absolute target and the op-cell learns from all of them what
an instruction does to a description.

### Objectives that do not fit

- **Instructions as linear operators.** Describing each instruction as a
  matrix acting on a learned embedding of values would make composition a
  matrix product and carry folds to unseen pairs, but no compact embedding
  makes the ALU linear: addition alone acts linearly on 2 dimensions and the
  bitwise operations alone on 32, but one embedding on which both do, and
  which tells every value apart, needs 2³¹ (findings 62 and 63).
- **Same-or-different objectives.** A contrastive loss such as InfoNCE pulls
  each example toward those marked equivalent and pushes it from all others,
  with no notion of how far; it collapses equivalents and drives every
  inequivalent pair toward perpendicular, losing the grading (finding 41).
- **A head that reproduces the immediate.** It would pin the essence to how
  an instruction is written, which collapse requires it not to encode: two
  equivalent spellings with different immediates cannot share a point from
  which one linear readout recovers two different immediates. The distance
  places immediates instead, by how much they change the output.

**One limit is built into averaging over states.** Two functions that differ
only on a tiny set of inputs — `SLTI x, 600` and `SLTI x, 601`, which differ
only at x = 600 — read distance 0 when no witness state lands there, and are
pulled together. That is correct for a smooth space; what keeps them
distinguishable is value prediction, whose training states are aimed at such
thresholds (see "Training").

---

## What is built in for good, and what is built in for now

The principle: build in what cannot be learned, learn the rest. Two things
are built in for good. **The register symmetry**: a rename cannot be learned
as an offset (above), so the state has one slot per register and reads and
writes select slots. And **the dataflow** — which instruction reads which slot
in which operand position — because it is the lower tier's emitted binding,
and consuming it as given is the tier contract.

Two things are built in for now, as fixed rules: the **liveness pass** that
removes dead instructions before the inputs are coloured, and the
**colouring** itself. Neither knows anything about any operation: both
operand positions of every operation are distinguished, and nothing is told
which operations commute. Both have a learned form, and together they are one
mechanism: a short message pass over the same dataflow graph, from the final
writers back to the inputs, each message built from the reading instruction's
content and the operand position. Liveness is then the direction of the pass
— a dead instruction is never reached — and the colour is the input's learned
embedding; Weisfeiler–Lehman colouring is what such a pass computes, with
the combination learned instead of fixed. The state machine is the forward
half of that pass; the learned pre-pass would be its backward half.

The fixed rules are a deliberate simplification: they keep a failure of the
encoder from being confused with a pass that has not yet learned liveness or
symmetry, and they give the learned pass a reference to be checked against
before it replaces them.

---

## Open problems

Each extends the skeleton "one slot per register; the 32 general-purpose
registers are the slots a rename reorders":

- **The PC and branches.** The PC is not an output of a chunk, so
  straight-line execution never enters the essence; what a taken branch
  contributes is open. If a PC effect is ever represented, the clean
  extension is an extra slot that renaming does not reorder.
- **Memory.** Loads and stores would be another slot renaming does not
  reorder. Whether the essence can capture memory dataflow — which addresses
  alias — is unproven, and the real risk to expressiveness. Out of scope for
  now: the generator gives a chunk containing one its tokens but no value
  prediction or distance target.
- **Validity.** The encoder reads an instruction's operands through the
  wiring, which needs a valid instruction, while a streaming compressor
  (STREAMING_COMPRESSOR.md) would hand it pieces of a token stream that may
  not be one. How the learned length and a check at parse time should divide
  that job is unresolved.
- **Capacity.** Whether a given state width has room for a rich binding and
  essence together is an empirical question.

---

## Training

### Loss terms

T1 and T2 train the same set of losses (`train_compressor`,
`compressor/train.py`). Every target is read off execution and dataflow;
there is no loss on reproducing the tokens and no hand-written equivalence
label. Value prediction (on the essence and on Φ), the distance regression
and the anchor weigh 1.0; the validity and binding losses 0.1 each.

**Validity.** A soft `(‖v‖ − is_valid)²` on the essence pulls its length to 1
for a valid unit (a complete instruction at T1, a well-formed chunk at T2) and
to 0 for an invalid input — part of an instruction, a piece spanning two, or
random tokens. It shapes validity only when the training data holds invalid
inputs (a config's `invalidity` block); data without them makes every target
1. The essence is not normalized: its length carries validity
and its direction meaning, and every other consumer reads its direction.
Training toward the unit sphere, rather than projecting onto it, keeps
validity readable (EXPERIMENT_LOG, phase 10).

**Binding.** Heads read the final per-register state, one score per register
slot:

- `live_in` / `live_out`: binary cross-entropy (BCE) on which registers are
  read and which written.
- `pc_writes`: BCE, from the essence, on whether the chunk writes the PC.
- `in_slot` / `out_slot`: the inputs in first-read order and the outputs in
  last-write order, as a ranking loss over the per-register scores (ListMLE,
  the likelihood of the true order under a ranking model; decoded by sorting
  the scores).

**Value prediction, as a set.** BCE on each bit of each output's value at
each input state, plus a bounded term on that value's size, from the unit-length
essence and each input's value (as 32 bits and one bounded smooth number)
and colour, in canonical role order; predictions matched to outputs by the
least-loss assignment (`vp_loss`). Inputs of equal role are ordered by
colour, never by register number (EXPERIMENT_LOG, finding 40).

**What value prediction measures.** The evaluator reads each input's value
from its bits; the smooth number beside them keeps close values close and
carries none of the resolution. The score is the essence composed with the
evaluator's ability to *evaluate* what the essence describes, so a function
carried perfectly can still score badly when applying it needs carries
propagated through many bits. Exact value prediction is therefore a demand
on both together. The essence carrying the function — what the next tier
needs — is the weaker half (METRICS.md says what it certifies and how to separate the
halves).

**Every output is predicted from the essence, none from another output's
prediction.** For `x4 = x + 1042 ; x7 = x4 + 4` the evaluator must produce
`x + 1046` for `x7` from the essence and the inputs. Chaining predictions is
possible — the outputs have a write order and the dataflow has no cycles —
but it is rejected on the tier contract: the next tier receives only the
essence, so a composite an iterative head can rebuild is not available to it,
and a chained head would raise the score while leaving the essence as
deficient for the consumer that matters.

Collapse and value prediction are both required: a value-prediction gain that
separates equivalent chunks is a regression.

**Distance and anchor.** The distance regression on Φ's points — every two
chunks of a batch, and each chunk against its neighbours, averaged
separately — and the anchor pulling each essence onto its Φ (see
"Collapse"). The anchor is what collapses equivalent spellings: value
prediction alone accepts any essence the evaluator can read.

### Input states

**Value prediction's input states are drawn fresh for every chunk, with
structure, and decide no labels.** With one fixed set the evaluator sees the
same few input values for every chunk, so it can memorize each instruction
shape's answers at them instead of evaluating, and it does: evaluators exact
at a fixed set fail at states they never saw (EXPERIMENT_LOG, finding 32). A
fresh draw per chunk makes memorizing impossible. What trains the evaluator is
how many distinct input values a training step sees, so a draw per chunk
needs far fewer states per chunk than one set shared by the batch (finding
33).

Uniform random 32-bit values are poor tests: a comparison against a 12-bit
immediate is constant over them, two registers almost never hold equal
values, and a sum almost never carries through all 32 bits. So each value is
drawn from a mixture — zeros, small and mid-range values, values near the
boundaries, powers of two, uniform values — and some positions copy an
earlier one exactly, within a few units, or negated (`draw_anchor_states`).
The drawn values are placed on the chunk's inputs in the order the chunk
first reads them (position 0 of a draw is `x0`, so input i takes position
i + 1), which is how the copies make two inputs equal, adjacent or opposite;
the evaluator then receives the inputs in canonical role order.

**A fraction of each chunk's states are aimed at its own boundaries**
(`datagen/aim.py`; the fraction is set in the data generator's
configuration). A boundary is a
place where an output changes: a comparison's threshold (`SLTI x, k` at k−1
and k), the same threshold straddled at a distance drawn up to 2¹¹, a value's
wrap-around point, and an add crossing a power of two. Each boundary takes
two states, one either side. A boundary on a computed value is moved back to
an input by solving through `ADD`, `ADDI`, `SUB`, `XOR` and `XORI` with the
other operand held fixed, and every aimed state is run and kept only if it
hits the intended value, so a failed aim costs a generic state, never a wrong
target. The exact threshold alone is not enough: the distance places
`SLTI k` and `SLTI k+256` close, and an evaluator trained only at the flip
point misplaces the threshold by hundreds (finding 42). The fixed scoring
states are never aimed.

**No structural label depends on the states.** Which reads an instruction's
outputs depend on is decided once per instruction form, at a fixed set of
test values — every pair of 0, 1, −1 and one generic value — which agrees with
thousands of rich states on every ALU form. A label read off the drawn states
would flip from chunk to chunk (`SLTIU x4, x5, 40` reads `x5` only where some
state puts a value below 40 there). The binding counts every such read, a dead
instruction's included, and every register the chunk writes, including one
rewritten with the value it held: `ADD x5, x5, x0` reads and writes `x5`. The
binding says what was read; the essence says what was computed, and there a
dead instruction leaves no trace.

**What remains to learn.** Every equivalence that leaves the live dataflow
graph unchanged collapses by construction. Every equivalence the op-cell
must compute does not emerge from value prediction, which gives both
spellings the same values and is satisfied by any essence it can read
(findings 38 and 39). The anchor collapses them. It reads only behaviour and
acts only on the essence, which ignores register names by construction; the
binding lives in the per-register state and the anchor never sees it. A
behaviour-only target on a single flat vector that also carried the binding
would erase the binding's distinctions, which is why a flat-vector encoder
cannot use one (EXPERIMENT_LOG, phases 12–13).

Objectives rejected for this encoder — collapse losses on flat vectors,
learned rename offsets, projection onto the unit sphere, losses on
reproducing tokens, an immediate head, InfoNCE — are recorded with their
evidence in EXPERIMENT_LOG.

### Training data volume

Unlimited. Every batch is generated fresh, so there is no fixed training set:
the generator is the dataset. Only the scoring set is fixed.

---

## What the testbed must show

1. **Equivalence collapse.** Every kind of equivalent spelling compresses to
   one point, against near-misses that stay apart.
2. **Distance preservation.** Distance between essences rises with
   behavioral distance, smoothly and monotonically. This is the central
   geometric measurement.
3. **Factored structure.** Changes to independent parts of a computation
   move the essence in independent (roughly perpendicular) directions.
4. **Interpolation.** A point between two essences corresponds to a
   computation between them: halfway between "add 10 to x5" and "add 20 to
   x5" lies something near "add 15 to x5". The hardest test, and the most
   novel.
5. **Search-based decoding.** Given an essence, search finds a chunk that
   computes the same function: a conditioned proposer suggests candidates,
   the compressor scores them, and running the best one checks it.
6. **Generalization to unseen equivalences.** Trained with no equivalent
   pairs at all, the encoder collapses equivalence kinds no training example
   names — evidence that it learned what programs compute, not which
   rewrites to undo.

METRICS.md defines how each is measured and what a number from it certifies.

### What success would and would not prove

It would show that learned compression can produce spaces with smooth,
factored, interpolable geometry; that equivalence can be defined by a
deterministic compressor and checked for free; that search can invert the
compression; and that a hierarchy of compressors gives coarse-to-fine
guidance to that search. It would not show that the approach works for
natural language, where meaning is fuzzy and distance subjective; that the
geometry holds for large programs; or that the encoder generalizes beyond the
programs its generator draws. RISC-V gives exact measurements that language
cannot, which is what makes the geometric claims checkable.

### Prior work

Binary code similarity detection — deciding whether two compiled functions do
the same thing — is a large literature, but it asks a different question.
It labels pairs same or different; this project trains on a graded
behavioral distance. It is scored on retrieval accuracy; this project
measures interpolation, factored structure, distance preservation and
search-based inversion. The closest work, Ex2Vec (2025), pre-trains by
simulating how instructions change registers, but toward better similarity
detection, not toward the geometry or toward decoding. This project is not a
code-analysis tool: RISC-V is the measuring instrument.
