# RISC-V Thought Compression Testbed

An experimental machine-learning research project. It asks whether learned
compression can turn a sequence of tokens into a vector — a "thought" — that
keeps its meaning and supports geometry: equal meanings at the same point,
similar meanings nearby, and arithmetic on meanings as arithmetic on vectors.
It tests the idea on computer programs, where meaning can be checked exactly,
before anyone tries it on language.

## Reading order

1. This file — what the project is, and a map of the repository.
2. [WHAT_IS_A_THOUGHT.md](WHAT_IS_A_THOUGHT.md) — the theory the project
   tests.
3. [RISCV_DESIGN.md](RISCV_DESIGN.md) — how the test is built, and why it is
   built that way.
4. [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) — the record of what has been tried
   and measured, as an index over one file per phase of the work. Read the
   index, then the phase it marks as current and the one before it; older
   phases are kept for the approaches they ruled out.
5. [METRICS.md](METRICS.md) — what each measurement means and when a number
   from it can be trusted. Read it before quoting any figure.
6. [TODO.md](TODO.md) — what the project is trying to reach, the open tasks,
   and where the work stands against them.

Two documents describe parts of the design that are not built:
[DECODER_STRATEGY.md](DECODER_STRATEGY.md), on turning a thought back into
instructions, and [STREAMING_COMPRESSOR.md](STREAMING_COMPRESSOR.md), on
compressing a continuous stream rather than fixed pieces of it.
[TRANSFERABLE_LESSONS.md](TRANSFERABLE_LESSONS.md) collects what carried over
from an earlier project (*Ancestry*, below). [probes/README.md](probes/README.md)
indexes the scripts that measure a trained model. How to generate training
data and run training is in `.claude/skills/datagen/SKILL.md`, and the rules
that keep generated data correct are in `CLAUDE.md`; read both before
changing data generation.

## The idea

Large language models summarize well, up to a point: at 2,000 words a summary
keeps the nuance, at 100 mostly the headlines, at 10 a title. Losing detail
is taken to be the price of compression. Yet the same models represent words
as vectors where `king − man + woman ≈ queen`: a vector can both keep a
word's meaning and support arithmetic. What if a whole document compressed
that way — so that `Romeo and Juliet − Renaissance Verona + 1950s New York`
pointed at *West Side Story*, and the result could be expanded back into
text?

A "thought" here is such a compressed representation: a point in a
continuous vector space, produced by a fixed compression function over a
sequence of tokens. Two sequences mean the same thing exactly when they
compress to the same point. Thinking becomes operations on those points —
combining them, taking differences, recombining.

Expressing a thought is a search: find the token sequence that compresses
nearest to it. Checking an expression comes for free — compress it and
compare it with the thought.

[WHAT_IS_A_THOUGHT.md](WHAT_IS_A_THOUGHT.md) develops the theory.

## Why RISC-V

Natural language has fuzzy meaning: there is no way to prove two sentences
mean the same thing, and *"I didn't say you should kill him"* changes meaning
with whichever word is stressed. Programs do not have that problem. RISC-V is
an open instruction set — the machine-level instructions a processor runs.
A processor computes in a few dozen *registers*, small numbered storage slots
that each hold one number, and an instruction says something like "add the
numbers in registers 1 and 2 and put the result in register 3".
Two sequences of RISC-V instructions mean the same thing exactly when running
them leaves the machine in the same state, and how differently they behave
can be measured by running them. That gives the project exact answers to
check its learned thoughts against, which language cannot.

RISC-V is the measuring instrument, not the goal. Success here is evidence,
not proof, that the approach can carry over to language.

## How it is built

**Tiers.** The compression is built as a hierarchy. The first tier, T1, turns
a single instruction into a thought. The second, T2, turns a short sequence
of instructions — a *chunk* — into one thought, and it sees only what T1
produced for each instruction, never the instructions themselves. Whether T2
can work from T1's output alone is the project's central question: if one
tier's output is enough for the next to build on, the hierarchy can keep
going. A third tier, T3, would combine T2's thoughts in turn.

**What a tier produces.** A tier reads its instructions one at a time and
keeps a running state for each of the processor's 32 registers. Its output
has two parts: the **essence**, a single vector that is the thought itself,
and the **binding**, a record of which registers feed which results, which
the next tier needs to connect the pieces. The model is built so that
renaming registers — using register 5 where another program used register 7
— changes the binding but cannot change the essence.

**What the essence must do.** Two things, and the theory needs both:

- *Keep the meaning.* The essence must say exactly what the chunk computes.
  This is tested by a separate network, the evaluator, which is given the
  essence and the chunk's input values and must produce its exact outputs —
  at input values no model has trained on.
- *Put equal meanings at the same point.* Two chunks that compute the same
  function must get the same essence, however differently they are written.
  Some such pairs come out equal by how the model is built: a register
  rename, independent instructions in another order, an extra instruction
  whose result is never used. The rest are learned: during training each
  chunk's essence is pulled toward a target computed from what the chunk does
  when run on sample inputs (the *behaviour anchor*), so every way of writing
  one function is pulled to the same place.

[RISCV_DESIGN.md](RISCV_DESIGN.md) gives the design in full and the reasons
for it.

## Ancestry

This project builds on [HATA](https://github.com/tophyr/hata), an earlier
attempt at thought compression with natural language (Llama 3.2 1B). Its
lessons about training, model design and evaluation shaped this one;
[TRANSFERABLE_LESSONS.md](TRANSFERABLE_LESSONS.md) lists what carried over.

## Repository

```
configs/      training-data definitions: each file fixes the mix of instructions
              and special cases the generator draws
emulator/     a reference RISC-V emulator, which defines what an instruction does
tokenizer/    turns instructions into tokens
datagen/      generates random instruction chunks and the training targets
              for each, by running them; writes them as batches in the
              project's binary format, RVT (native/: the slow parts, in Rust)
compressor/   the tier model and its training loop
scripts/      entry points for training and evaluation
probes/       scripts that measure a trained model (see probes/README.md)
multinode_gen.sh  runs data generation on a second machine and streams it back
```

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

Training reads its data as a stream: `datagen` generates batches on CPU
workers and writes them to standard output, and a trainer reads them from
standard input.

```bash
python -m datagen <data flags> | python scripts/train_t2_encoder.py <model flags>
```

The exact commands for training T1 and T2 are in
`.claude/skills/datagen/SKILL.md` and nowhere else, so they cannot drift
apart; `scripts/run_t2.sh` trains and scores a T2 end to end.

