# Phase 17 (IN PROGRESS): the behaviour anchor

**Status: open.** A pairwise distance term pulls together only the
equivalent pairs a batch holds, so collapse in phase 16 reached exactly the
families the partner pairs drew (phase 16, findings 53 and 56). This phase
replaces pairing with an absolute target. Each essence is pulled to Φ(its
behaviour): a learned function of the chunk's register file at the shared
witness states, taken under every placement of its inputs and pooled over
the placements as a set (`BehaviourAnchor`, `compressor/model.py`;
`anchor_loss`, `compressor/train.py`). Equivalent chunks then share one
target whether or not any batch pairs them. The alternative that was tried
first, describing each instruction as a linear operator on a learned value
embedding so that composition is a matrix product, cannot be exact on the
RV32I ALU at any feasible size (findings 62 and 63). With the anchor and a
corpus that shows degenerate operands, a T1 trained with no partner pairs is
exact at every held-out value and collapses every partner group as tightly
as phase 16's paired T1 (findings 64 and 65); the frozen T1 is
`runs/t1_anchor_degen_500k`. T2 over it, also without partner pairs, is in
training.

## Findings

**62. No exact linear lift of the ALU exists below the full function space.**
For each instruction f to act on a value embedding ψ as a matrix,
K ψ(x) = ψ(f(x)), ψ must span a space of observables closed under composition
with every operation. `probes/linear_lift.py` computes the smallest such
space on n-bit values, n = 2–9:

| operations | starting observables | dimension |
|---|---|---|
| `ADDI`, `SLLI` | the dyadic Fourier phases e^{2πix/2^(j+1)} and 1, from which a nonlinear decoder reads every bit | n + 1 |
| `XORI`, `ANDI`, `SLLI` | the n bits and 1 | n + 1 |
| `ADDI`, `XORI` | either set | 2ⁿ, the whole function space |

Addition is linear on phases and bitwise operations on bits, and nothing
smaller than every function of the value is closed under both. At 32 bits an
exact lift is 2³²-dimensional, so a compact one is approximate and its error
compounds along a chunk.

**63. A learned linear lift trained on single instructions transfers some
folds and is not exact.** A value embedding ψ (an MLP from the 32 bits, 256
wide), a decoder, and a hypernetwork from (opcode, immediate) to a 256×257
operator, trained 6,000 steps on the nine unary I-type operations at
structured values with K ψ(x) ≈ ψ(f(x)) weighted 0.1 beside exact decoding
(`probes/operator_lift.py`, its defaults). Decoded through operator
products at held-out structured values:

| chain depth | exact | lowest |
|---|---|---|
| 1 | 98.51% | `ADDI` 86.9% |
| 2 | 94.98% | `ADDI` 63.3% |
| 3 | 93.60% | `ADDI` 65.7% |

Operator distance, relative, on the value manifold, against a near-miss:
`SLLI 1` twice against `SLLI 2` 0.034 (against `SLLI 3` 0.80); `ANDI 255`
then `ANDI 15` against `ANDI 15` 0.044 (against `ANDI 7` 0.18); `ADDI 5`
then `ADDI 7` against `ADDI 12` 0.21 (against `ADDI 13` 0.39). With the
linearity weight at 1 the embedding gives up the bits to make the operators
linear (decoding loss 0.63); at 0 the operators stop composing (linearity
error 87). The product structure carries folds no pair showed where the lift
is good, which is the property the anchor keeps without the linearity.

**64. Without partner pairs a T1 collapses its partner groups only under the
anchor, and only once the corpus shows the degenerate spellings.** T1s of
the frozen configuration (500k-step schedule, distance term), trained on
corpora with no partner pairs, scored by `probes/frame_scorecard.py` (500
pairs per group, 20 held-out batches), partner groups equivalent (copy /
zero / double / sign / constant):

| | step | vp exact | partner groups equivalent | aliasing / unrelated |
|---|---|---|---|---|
| anchor, writers corpus | 50k | 99.20% | 0.259 / 0.378 / 0.017 / 0.242 / 0.082 | 1.050 / 1.123 |
| no anchor, writers corpus | 50k | 99.05% | 0.152 / 0.123 / 0.076 / 0.242 / 0.546 | 1.064 / 1.128 |
| anchor, degenerate operands | 100k | 99.82% | 0.006 / 0.003 / 0.009 / 0.006 / 0.013 | 1.079 / 1.127 |
| no anchor, degenerate operands | 100k | 99.70% | 0.012 / 0.002 / 0.040 / 0.021 / 0.525 | 1.081 / 1.133 |

On the writers corpus the anchor gives every equivalent pair one target (the
anchor chord between partner spellings is 0 to float precision) and the
essence misses it on spellings a uniform draw rarely makes — `XORI x,x0,0`,
`ANDI x,x,0`, `SLTIU x,x,0`, essence-to-anchor chord up to 1.1. The
degenerate-operand corpus (`degenerate: {rate: 0.25}`,
`datagen.generate.degenerate_operands`: a quarter of instructions given an
immediate of 0 or ±1, a shift of 0, 1 or 31, an x0 source, an aliased
operand or an in-place destination, as unpaired rows) shows those spellings;
with it the anchored T1 collapses every group as tightly as phase 16's
paired T1 (finding 59: 0.0001–0.010), and without the anchor the constant
group stays apart.

**65. A T1 trained with the anchor and no partner pairs is exact at every
held-out value and collapses its partner groups as tightly as the paired
T1.** `runs/t1_anchor_degen_500k`: the frozen configuration (500k steps,
distance term, three-layer vp head) with `--anchor-weight 1.0` on
`configs/instr_alu_writers_degen025_aim050.json`, generation on odin, 13
ms/step sharing the GPU. Against the same corpus without the anchor
(`runs/t1_control_degen_500k`) and phase 16's paired T1 (finding 59), on
the held-out corpus `runs/eval/t1_heldout64_single.rvt`
(`probes/frame_scorecard.py`, 2,000 pairs per class; `probes/near_miss.py`):

| | anchor, no pairs | no anchor, no pairs | finding 59 (partner pairs) |
|---|---|---|---|
| vp exact at held-out anchors | **100%** (0 of 2,457,600 failing) | 100% (0) | 99.9998% (5) |
| leak check | 11.12% | 11.40% | 10.74% |
| wiring exact | 100% | 100% | 100% |
| partner groups equivalent (copy / zero / double / sign / constant) | 0.0018 / 0.0010 / 0.0024 / 0.0009 / 0.0052 | 0.0045 / 0.0008 / 0.0080 / 0.0021 / **0.6375** | 0.0024 / 0.0002 / 0.0025 / 0.0001 / 0.0103 |
| their contrasts | 0.86 / 1.21 / 1.06 / 0.39 / 1.01 | 0.86 / 1.21 / 1.10 / 0.40 / 1.04 | — |
| aliasing control / unrelated | 1.088 / 1.122 | 1.087 / 1.123 | 1.086 / 1.120 |
| `ADDI` k vs k+1 / k+512 / `ADD` vs `SUB` / `SLLI 3` vs `4` | 0.467 / 0.598 / 1.112 / 1.081 | 0.484 / 0.695 / 1.112 / 1.002 | 0.468 / 0.658 / 1.095 / 0.964 |

The constant group — `ADDI x,x0,k`, `ORI x,x0,k`, `XORI x,x0,k` and the
like, one function from structurally different spellings — collapses only
under the anchor; the groups whose spellings share a wiring shape come
close without it. One seed each.
