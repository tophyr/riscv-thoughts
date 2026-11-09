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
embedding so that composition is a matrix product, needs a 2³¹-dimensional
embedding to be exact on the RV32I ALU (findings 62 and 63). With the anchor and a
corpus that shows degenerate operands, a T1 trained with no partner pairs is
exact at every held-out value and collapses every partner group as tightly
as phase 16's paired T1 (findings 64 and 65); the frozen T1 is
`runs/t1_anchor_degen_500k`. A T2 over it, also with no pairs and with chunk
shapes the corpus ties on purpose, collapses every probed class and matches
the paired T2's value prediction at 1M steps (findings 66 and 67). It holds
the aliasing control closer than its behaviour, which three changes to Φ's
reading of the fixed witness record do not lift (findings 68, 69 and 71),
and the witness states quantize a comparison's threshold (finding 70).

## Findings

**62. An exact linear lift of the ALU needs 2ⁿ⁻¹ dimensions on n-bit
values: 2³¹ at 32 bits.** For each instruction f to act on a value embedding
ψ as a matrix, K ψ(x) = ψ(f(x)), the span of ψ's coordinates must be a space
of functions closed under composition with every f, and ψ must tell every
value apart for any decoder to read it. Each family alone is compact: x+c for
every c acts on the 2 real dimensions of e^{2πix/N}, which already separate
every value, and x^c for every c on the n bits. Together they are not.
`probes/linear_lift.py` decomposes the function space into the pieces
invariant under both, for n = 2–7: their dimensions are 1, 1, 2, 4, …,
2ⁿ⁻¹, and the only union of pieces that separates the values contains the
largest, 2ⁿ⁻¹. A lower bound of the same size follows from the group the two
generate (inferred, not computed past n = 7): it contains 2ⁿ⁻¹ commuting
involutions — flip the top bit when the low bits equal a, one per a — which
a faithful matrix representation must diagonalise together with distinct
±1 sign patterns, needing a dimension per involution. A compact lift is
therefore approximate, and its error compounds along a chunk.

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

**66. Without pairs, a T2 collapses composed equivalents only under the
anchor, and only for the chunk shapes training shows.** T2s over finding
65's T1 on `configs/instr_alu_writers_chain010_degen025_aim050.json` (no
partner pairs; the degenerate block then edited single operands only), the
phase 16 T2 cell otherwise, scored on `runs/eval/t2_heldout64_len2.rvt`
(`probes/frame_scorecard.py`, `probes/novel_equivalences.py`,
`probes/partner_chunks.py`; equivalent pair, near-miss in parentheses):

| | anchor, 130k of 1M | anchor, 300k of 1M | no anchor, 150k (annealed) |
|---|---|---|---|
| vp exact | 94.43% | 98.11% | 95.43% |
| commutative swap on a shared operand | 0.030 | 0.019 | 0.432 |
| reassociation / same-value write | 0.052 / 0.028 | 0.053 / 0.025 | 0.211 / 0.434 |
| doubling twice against `SLLI 2` | 0.26 (1.00) | 0.39 (1.09) | 1.09 (1.05) |
| `ANDI` / `ORI` folds | 0.26 / 0.20 | 0.16 / 0.16 | 0.86 / 0.97 |
| shift folds / negation flip / add then subtract | 0.46–0.51 / 0.61 / 0.43 | 0.35–0.40 / 0.70 / 0.30 | 1.09–1.14 / 1.06 / 0.98 |
| cancelling pair | 0.89 (0.97) | 0.97 (0.93) | 1.19 (1.21) |
| aliasing control / unrelated | 0.695 / 1.245 | 0.714 / 1.249 | 0.861 / 1.252 |

Without the anchor nothing the op-cell must compute collapses. With it every
class moves toward collapse with no pair in training, and stalls on the
folds and the cancelling pair. At 300k the anchor gives every rewrite's two
spellings one target (anchor chord 0.0000) and natural chunks sit 0.027 from
theirs, but fold-shaped chunks — a later instruction overwriting the
register an earlier one wrote and it reads — miss theirs by 0.28, and the
cancelling spelling by 0.97: 0.5% of the corpus's two-instruction chunks
have that shape, and none cancels. The degenerate block now also edits
chunks (`degenerate_chunk`): a later instruction takes an earlier one's
opcode, overwrites its register, takes a related immediate (equal, negated,
off by one), each independently, which lifts the shape to 3.5% and makes
cancelling `ADDI`/`XORI` pairs about 8 in 100,000 chunks with the opcode mix
unchanged. The aliasing control sits at 0.70–0.71, below phase 16's 0.825.

**67. With the chunk-level degenerate edits, a T2 trained with no partner
pairs collapses every probed class, matches the paired T2's value
prediction at the same budget, and holds inequivalent pairs closer than
the paired T2 does.** Finding 66's anchored cell on the same config with
the chunk edits (`runs/t2_len2_d512_s1000000_dep4_vp12_pool16_dist1.0_anchor1.0_chunkdegen_alu_writers_chain010_degen025_aim050`,
30–35 ms/step), against phase 16's set-evaluator T2s trained on partner
pairs (findings 60 and 61):

| | no pairs, 300k | no pairs, 600k | no pairs, 1M | finding 60 (pairs, 1M) | finding 61 (pairs, 3M) |
|---|---|---|---|---|---|
| vp exact | 98.10% | 99.16% | **99.5638%** (21,089 of 4,835,008 failing) | 99.5605% (21,248) | 99.8965% (5,006) |
| — outputs depending on 3 / 2 / 1 / 0 inputs | 73.5 / 97.7 / 98.9 / 99.6% | 83.1 / 98.9 / 99.7 / 99.9% | 88.0 / 99.5 / 99.8 / 100% | 89.2 / 99.5 / 99.8 / 99.997% | 96.1 / 99.9 / 99.9 / 100% |
| finding 53's classes, equivalent | 0.075–0.422 | 0.048–0.131 | **0.030–0.069** | 0.002–0.089 | 0.002–0.035 |
| — shift folds (finding 56's held-out family) | 0.19 / 0.42 | 0.087 / 0.100 | **0.059 / 0.069** (near-miss 0.84) | — | — |
| partner rewrites, equivalent | 0.0007–0.171 | 0.0007–0.099 | 0.0008–0.071 | 0.0006–0.065 | 0.0002–0.046 |
| commutative swap on a shared operand | 0.021 | 0.012 | 0.007 | 0.109 | 0.031 |
| binding exact per chunk | 100% | — | 100% | 100% | 100% |
| aliasing control / unrelated | 0.722 / 1.246 | 0.725 / 1.248 | **0.727** / 1.249 | 0.811 / 1.254 | 0.825 / 1.255 |

No pair of any kind is in training; every class collapses, the shift folds
included, which with pairs collapsed only when shift pairs were drawn
(finding 56). The aliasing control is held at 0.73 where the behaviour
target puts it at a chord of 1.02: on 192 aliasing pairs at 600k the anchor
chord is 0.772 and the essence chord 0.773, so the essence follows Φ, and
Φ, constrained only through the anchor loss, places the pair closer than
its behaviour. One seed.

**68. Grading Φ with the distance term does not lift the aliasing control.**
Finding 67's cell with the distance loss also applied to Φ's outputs
(`runs/t2_len2_d512_s1000000_dep4_vp12_pool16_dist1.0_anchor1.0_phigrade_alu_writers_chain010_degen025_aim050`,
stopped at 300k of 1M), against finding 67's run at the same step:

| at 300k | Φ graded | finding 67 |
|---|---|---|
| aliasing control / unrelated | 0.731 / 1.248 | 0.722 / 1.246 |
| aliasing pairs: target / anchor / essence chord | 1.022 / 0.779 / 0.780 | 1.022 / 0.772 / 0.773 (at 600k) |
| vp exact | 97.47% | 98.10% |
| finding 53's classes / partner rewrites, equivalent | 0.078–0.208 / 0.0006–0.165 | 0.075–0.422 / 0.0007–0.171 |

A Φ held to the same Sammon-weighted distance loss places the aliasing pair
where the ungraded one did, at the cost of 0.6 points of value prediction.
The weighting puts the leftover distortion on far pairs by design, and the
pair is far (target chord 1.02); the paired T2 holds it at 0.825 under the
same weighting (finding 61). What adds the anchor's further 0.1 is not
isolated. The change is reverted.

**69. The anchor's weight does not set the aliasing control; Φ's placement
does.** Finding 67's cell with the anchor at weight 0.3
(`runs/t2_len2_d512_s1000000_dep4_vp12_pool16_dist1.0_anchor0.3_alu_writers_chain010_degen025_aim050`,
stopped at 300k of 1M), against finding 67's run (weight 1.0) and finding
66's control (no anchor, 150k, annealed), same corpus and T1:

| | anchor 1.0, 300k | anchor 0.3, 300k | no anchor, 150k |
|---|---|---|---|
| aliasing control / unrelated | 0.722 / 1.246 | 0.727 / 1.250 | 0.861 / 1.252 |
| aliasing pairs: anchor / essence chord (target 1.022) | 0.772 / 0.773 (600k) | 0.776 / 0.776 | — |
| vp exact | 98.10% | 98.07% | 95.43% |
| doubling twice; `ANDI` / `ORI` / shift folds | 0.095; 0.106 / 0.075 / 0.19–0.42 | 0.86; 0.17 / 0.16 / 0.30–0.36 | 1.09; 0.86 / 0.97 / 1.09–1.14 |
| cancelling pair / named folds | 0.106 / 0.171 | 0.204 / 0.368 | 1.194 / 0.818 |

At a third of the weight the essence still sits on Φ's placement of the pair
(0.776) and collapse loosens; without the anchor the pair sits at 0.861. The
compression is Φ's code, whatever its weight. Not tested: whether it comes
from Φ summing per-position column encodings, under which `x+x` (one input
read) and `x+y` (two) share every column but the output under most
placements.

**70. The witness states quantize a comparison's threshold, with or without
the anchor.** Of the 4,096 `SLTI` thresholds in the 12-bit range, one input
position's 64 witness values separate 16 (`SLTIU` 17); the four positions
hold 52 distinct values inside the range. `ADDI`, `XORI` and `ANDI` get 4,096
distinct records each. Essence chords between `SLTI x,k` and `SLTI x,k+dk`,
400 random k, split by whether a witness value on the input positions lies
in [k, k+dk):

| dk | finding 65's T1 (anchor), none between / one between | the same corpus without the anchor |
|---|---|---|
| 1 | 0.005 (98% of k) / 0.020 | 0.007 / 0.029 |
| 16 | 0.003 (92%) / 0.121 | 0.005 / 0.132 |
| 64 | 0.007 (79%) / 0.140 | 0.008 / 0.150 |

The threshold axis is a staircase with a step at each witness value, under
both models, because the distance target reads the same states; value
prediction, trained at fresh aimed anchors, stays exact (finding 65).

**71. Φ reading only each position's change does not lift the aliasing
control, and lets a near-miss fall toward its equivalent.** Finding 67's
cell with Φ encoding each input position's XOR with the value placed on it,
masked to zero where the chunk leaves the register unchanged
(`runs/t2_len2_d512_s1000000_dep4_vp12_pool16_dist1.0_anchor1.0_phidelta_alu_writers_chain010_degen025_aim050`,
stopped at 300k of 1M), against finding 67's run at the same step:

| at 300k | Φ on changes | finding 67 |
|---|---|---|
| aliasing control / unrelated | 0.742 / 1.250 | 0.722 / 1.246 |
| aliasing pairs: anchor / essence chord (target 1.022) | 0.756 / 0.754 | 0.772 / 0.773 (600k) |
| vp exact | 98.01% | 98.10% |
| `ANDI` fold, equivalent / near-miss | 0.102 / **0.289** | 0.106 / 0.728 |
| shift folds; doubling twice | 0.12–0.20; 0.118 | 0.19–0.42; 0.095 |

The columns `x+x` and `x+y` share are not what compresses the pair: Φ on
changes alone places it closer still. The change is reverted. Φ reads the
record as one fixed fingerprint per column, so the witness states fix both
its identity cells and its distances (finding 70); what sets the aliasing
pair's placement within that is not isolated.
