# Phase 17 (IN PROGRESS): the behaviour anchor

**Status: open.** A pairwise distance term pulls together only the
equivalent pairs a batch holds, so collapse in phase 16 reached exactly the
families the partner pairs drew (phase 16, findings 53 and 56). This phase
replaces pairing with an absolute target: each essence is pulled to Φ(its
behaviour), a learned function of the chunk's behaviour (`BehaviourAnchor`,
`compressor/model.py`; `anchor_loss`, `compressor/train.py`), so equivalent
chunks share one target whether or not any batch pairs them. Describing each
instruction as a linear operator on a learned value embedding instead needs
a 2³¹-dimensional embedding to be exact on the RV32I ALU (findings 62, 63).

The first Φ read the register file at the 64 fixed witness states as one
record. With it and a corpus showing degenerate operands and chunk shapes,
a T1 trained with no partner pairs is exact and collapses every partner
group, and a T2 collapses every probed class at the paired T2's value
prediction (findings 64–67); but it holds the aliasing control closer than
its behaviour (68, 69, 71) and makes a comparison's threshold a staircase,
since identity is defined by the sample of states (70). Φ was therefore
rebuilt as an expectation over states drawn fresh for each row (72–74),
which at T2 placed near-misses about eight times too close, since near
functions almost never share a batch (75). Near copies of each row placed in
the batch calibrate that range (76, 77); a comparison's threshold must not be
moved in them, and Φ's bitwise features read a power-of-two gap as near. Φ
then had to be made decodable by the evaluator itself (78, 79). In the
current design (80) each row brings 16 neighbours only Φ sees and Φ reads 256
states; a T2 trained to 3M steps collapses every probed class and decodes
the shift folds, at 99.11% vp against the fixed-record Φ's 99.56% at equal
rows seen (three-input outputs 91.4% against 88.0%), and the negation flip
decodes at 56%. Its remaining vp failures lie mostly in three rare chunk
shapes (82): independent immediate pairs, worst where the two share an
opcode, whose immediates reach the written slots exactly and which the
model's pool and evaluator forms learn given enough examples (83); and
composed chunks, failing as the evaluator's addition through a composed
value, with accuracy that tracks rows seen (86). Fine-tuning on a corpus
dense in same-opcode pairs cuts their failures 2.8× in 1M steps with the
anchor on, to 99.35% vp; with the anchor off they fall 7× in 150k steps, at
a cost in collapse (84, 85). Φ trained alone at width 256 was not converged
enough to show whether width limits it (81).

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

**72. Fresh witness states per batch for the distance target keep a T1 as
good and lift its aliasing control slightly; the threshold staircase shrinks
but stays.** Each training batch draws its own 64 exchangeable witness
states, shared by its rows (`draw_witness`, `datagen/__main__.py`; scoring
corpora keep the fixed set). T1 `runs/t1_fresh_witness_500k` (with the
unweighted expectation Φ of finding 73): vp 100%, partner groups
0.0013–0.0058, aliasing control 1.099 / 1.129 unrelated (fixed witness:
1.086 / 1.121). `SLTI k` vs `k+16` across a fixed-witness value 0.078
(fixed witness 0.092), within a cell 0.005, equal to `k+1`. Untested alone
at T2.

**73. Φ as an expectation over fresh states: equivalence in expectation,
graded targets, at T1.** Φ is a learned function of the mean, over 64 states
drawn fresh for each row, of a learned encoding of each state's (inputs,
outputs) at the canonical placement — the anchor's input distribution is
exchangeable across positions, so one placement suffices
(`BehaviourAnchor`, `Batch.fr_*`). Its expectation depends only on the
function, and two functions' targets differ by at most a multiple of their
disagreement probability. A uniform draw rarely lands where near thresholds
differ (one input in 10⁴), so each row's states come from a proposal that
puts half of them near the row's input-register comparison thresholds,
each weighted by p/q under a closed-form input distribution
(`datagen/anchor_states.py`; the weighted draw is unbiased,
`datagen/tests/test_anchor_states.py`). Variants, T1, 500k steps:

| Φ | vp | partner groups | aliasing / unrelated | `ADDI` k+1 / k+512 | Φ noise (8-draw) |
|---|---|---|---|---|---|
| unweighted, nonlinear after the mean | 100% | 0.0008–0.0052 | 1.086 / 1.121 | 0.495 / 0.530 | 0.003 |
| weighted, linear after the mean (exact) | 99.9996% | 0.0018–0.024 | 1.021 / 1.117 | 0.815 / 0.336 | 0.059 |
| weighted, unit per-state encodings | 99.9995% | 0.0019–0.022 | 0.845 / 1.092 | 0.886 / 0.549 | 0.044 |
| weighted, normalized by the weights' sum | 100% | 0.0010–0.0052 | 1.098 / 1.130 | 0.474 / 0.522 | 0.0023 |
| the last with relational per-state features (finding 74) | 100% | 0.0014–0.0065 | 1.099 / 1.129 | 0.474 / 0.582 | 0.0021 |

Exact equivalence under weights requires nothing nonlinear after the mean,
which made targets noisy (the per-row mean weight varies 11% on aimed rows)
and wrecked the geometry; normalizing by the weights' sum restores it, at
an O(1/64) bias between spellings whose thresholds differ. Φ grades
`SLTI k` vs k+1 / k+16 / k+64 / k+512 at 0.002 / 0.009 / 0.020 / 0.098, but
the essence inside a witness cell still reads k+16 (0.003) no farther than
k+1 (0.005) (`probes/threshold_grading.py`).

**74. A per-state relational encoding concentrates the relation an
operation imposes.** Offline, untrained encoders, at shared states: random
features (MLP or bilinear) keep 3–10% of the per-state difference between
near functions after averaging; structured comparisons keep it whole. Most
discriminating single feature, per state, in σ: output bits alone (shifts
0.95), each output XOR and minus each input (XOR / ADDI constants: exact),
bit-offset agreement of each output against each input (shifts 1.54,
`x+y` vs `x+x` 2.41). These three (`relational_features`,
`compressor/model.py`) give every tested pair ≥ 0.65σ per state.

**75. At T2 the expectation Φ collapses near-misses onto equivalents.**
T2s over the self-normalized T1 (and over the relational T1 with the
distance term also on Φ), the pair-free cell with the fresh distance
witness, at 300k, against finding 67 (fingerprint Φ, fixed witness):

| at 300k | relational Φ | self-normalized Φ | finding 67 |
|---|---|---|---|
| `ANDI` / `SLLI` / `SRLI` fold, equivalent / near-miss | 0.143/0.137, 0.149/0.135, 0.146/0.177 | 0.087/0.503, 0.138/0.151, 0.156/0.171 | 0.106/0.728, 0.355/0.853, 0.296/0.739 |
| doubling twice, equivalent / near-miss | 0.128 / 0.658 | 0.099 / 0.491 | 0.095 / 1.087 |
| aliasing control / unrelated | 0.620 / 1.249 | 0.556 / 1.245 | 0.722 / 1.246 |
| vp exact | 96.65% | 97.04% | 98.10% |

On the relational run's checkpoint, Φ itself puts equivalent spellings at
its noise (0.020–0.023) and the near-misses at 0.13–0.15 — separated, but
about 8× below their behaviour targets (0.54–1.17) — while the essence sits
about 0.13 from Φ's point, as finding 67's did at 300k. Φ's long-range
scale is calibrated by the distance term on the pairs a batch holds, which
are nearly always unrelated; near-miss pairs almost never share a batch, so
nothing calibrates its short-range scale, and the mean over states
compresses it. The fingerprint Φ needed no such calibration: near
functions' records differ in every state.

**76. Near pairs placed in the batch and averaged apart calibrate Φ's short
range at T1; a comparison's threshold must not be one of them, and Φ's code
still reads an immediate's bits.** A quarter of each batch's valid rows are
*contrast companions*: a copy of another row of the same batch with one
operand of one instruction changed (`contrast_edit`, `datagen/generate.py`;
config block `contrast: {rate: 0.25}`; each row's `companion` field names the
row it copies). With probability 0.75, when the row has an immediate other
than a comparison's threshold, the immediate moves by a signed amount drawn
log-uniform in 1..2047 (a shift amount by 1 or 2); otherwise a source
register changes. The edit lists no equivalence and the targets are the
behavioural distance as always. The distance term acts on Φ only (the essence
is held by the anchor and value prediction), and it averages the companion
pairs apart from the other pairs and adds the two means (`distance_loss`,
`compressor/train.py`). In a single mean the companions carry 0.25% of a T1
batch's pair weight, and with them in one mean (steps up to 64,
`runs/t1_anchor_contrast_500k`) Φ sits 0.1–0.4
below its targets on the companion pairs themselves; averaged apart it tracks
them at every step size (`ADDI` steps 513–2047: target 1.07, Φ 1.00).

T1s of the frozen recipe (500k steps, `--anchor-weight 1.0`), scored on
`runs/eval/t1_heldout64_single.rvt` (`probes/frame_scorecard.py`, 2,000 pairs
per class; `probes/near_miss.py`, 2,000 pairs per gap;
`probes/threshold_grading.py`, 400 thresholds). The first column is finding
73's last row (no companions, distance term on the essence and Φ); the other
two use companions averaged apart, with and without threshold moves among the
edits:

| | relational Φ (`runs/t1_anchor_rel_500k`) | companions, thresholds moved (`runs/t1_anchor_contrastmean_500k`) | companions, thresholds kept (`runs/t1_anchor_contrastnocmp_500k`) |
|---|---|---|---|
| vp exact at held-out anchors | 100% | 100% | 100% |
| partner groups, equivalent | 0.0014–0.0065 | 0.0019–0.0183 | 0.0026–0.0214 |
| aliasing control / unrelated | 1.099 / 1.129 | 1.100 / 1.119 | 1.100 / 1.114 |
| `ADDI` k vs k+1 / 17 / 100 / 700 (targets 0.579 / 0.906 / 1.004 / 1.069) | 0.474 / 0.692 / 0.804 / 0.959 | 0.610 / 0.824 / 0.979 / 1.028 | 0.580 / 0.906 / 0.942 / 1.002 |
| `ADDI` k vs k+511 / k+512 (both 1.060) | 0.770 / 0.582 | 0.768 / 0.468 | 0.738 / 0.459 |
| `SLTI` threshold grading, rank correlation | 0.636 | 0.565 | 0.619 |

The threshold rank correlation is Spearman's, over gaps 1, 3, 17, 63 and 255,
between the essence chord of `SLTI x,k` against `SLTI x,k+dk` and the true
probability that an input falls between the two thresholds. Over gaps 3, 5,
17, 63 and 255 it reads 0.497 / 0.272 / — for the first two columns: moving a
threshold by up to 2047 gives a companion whose target reads 0 in 75–100% of
batches, since the 64 witness states rarely fall between near thresholds, and
averaged apart those companions pull thresholds together. With threshold
moves excluded the threshold grading is the relational T1's and the generic
immediate gaps sit within 0.07 of their targets, at the cost of partner groups
about three times looser. A power-of-two gap changes one or two bits of the
constant and reads about 0.3 closer than its neighbours under all three
models: Φ's per-state features are bitwise (`relational_features`), and
log-uniform steps almost never land on an exact power of two, so nothing in
training corrects it. One seed each.

**77. At T2, contrast companions give Φ near-miss distances near their
behaviour targets, and the essence follows Φ on near-misses; the shift folds'
equivalent pairs are held apart by how far the essence sits from Φ, and value
prediction pays 2.3 points at 300k.** T2 over finding 76's T1
(`runs/t1_anchor_contrastnocmp_500k`) on
`configs/instr_alu_writers_chain010_degen025_aim050_contrast025.json`, the
pair-free cell of finding 67 otherwise (1M-step schedule), scored at its 300k
checkpoint
(`runs/t2_len2_d512_s1000000_dep4_vp12_pool16_dist1.0_anchor1.0_contrastmean_alu_writers_chain010_degen025_aim050_contrast025/ckpt_300k`).
Per class of `probes/novel_equivalences.py`, 300 pairs, equivalent pair /
near-miss: the behaviour target chord (`register_distance_targets`, fixed
witness states), Φ's chord (one draw of anchor states per row), the
essence's chord, and the mean chord between each essence and its Φ:

| class | target | Φ | essence | essence to Φ |
|---|---|---|---|---|
| `ANDI` fold | 0 / 0.550 | 0.090 / 0.517 | 0.145 / 0.521 | 0.139 |
| `ORI` fold | 0 / 0.513 | 0.064 / 0.525 | 0.099 / 0.526 | 0.097 |
| `SLLI` fold | 0 / 1.165 | 0.094 / 0.889 | 0.358 / 0.884 | 0.231 |
| `SRLI` fold | 0 / 1.065 | 0.093 / 0.791 | 0.348 / 0.778 | 0.228 |
| negation flip | 0 / 1.125 | 0.037 / 0.777 | 0.160 / 0.755 | 0.099 |
| doubling twice | 0 / 1.140 | 0.092 / 1.046 | 0.107 / 0.994 | 0.120 |
| add then subtract | 0 / 0.579 | 0.034 / 0.552 | 0.105 / 0.564 | 0.072 |

Against findings 67 and 75 at 300k (1,000 pairs per class,
`probes/novel_equivalences.py`; `probes/frame_scorecard.py` on
`runs/eval/t2_heldout64_len2.rvt`):

| at 300k | companions | finding 75, relational Φ | finding 67, fingerprint Φ |
|---|---|---|---|
| `ANDI` / `SLLI` / `SRLI` fold, equivalent / near-miss | 0.141/0.511, 0.359/0.892, 0.352/0.795 | 0.143/0.137, 0.149/0.135, 0.146/0.177 | 0.106/0.728, 0.355/0.853, 0.296/0.739 |
| doubling twice, equivalent / near-miss | 0.107 / 0.994 | 0.128 / 0.658 | 0.095 / 1.087 |
| aliasing control / unrelated | 0.810 / 1.247 | 0.620 / 1.249 | 0.722 / 1.246 |
| commutative swap on a shared operand | 0.072 | — | 0.021 |
| vp exact (outputs depending on 3 inputs) | 95.78% (68.9%) | 96.65% | 98.10% (73.5%) |

Φ's near-misses sit at 0.68–1.0 of their targets (finding 75: about an eighth),
its equivalent pairs at 0.03–0.09 on one draw each, and the aliasing control
rises toward its target of 1.02. The essence lands on Φ's near-miss distances;
where the essence sits far from Φ (the shift folds, 0.23) its equivalent pairs
are as far apart as finding 67's. One seed.

**78. Φ's point is less decodable than the essence, and averaging out Φ's
sampling noise recovers little of the gap: at T2 the anchor and value
prediction pull the essence toward different points.** On finding 77's 300k
checkpoint, frozen (encoder and Φ), fresh twelve-layer vp heads were trained
from scratch on fresh batches of the T2 contrast corpus (Adam, learning rate
3·10⁻⁴), one reading the essence and the others reading Φ, and scored on 8
batches of `runs/eval/t2_heldout64_len2.rvt` (vp exact over (chunk, state,
output) triples, Φ computed the same way at scoring as in training).
Scratch scripts, not in the tree.

| head reads | 5k steps | 10k | 15k | 30k | 40k |
|---|---|---|---|---|---|
| the essence | 45.5% | 58.5% | 66.5% | 80.8% | 79.6% |
| Φ, one draw of anchor states per row | 42.6% | 49.4% | 52.3% | 61.7% | 65.3% |
| Φ, mean of 8 draws per row | 43.8% | 51.0% | 54.9% | — | — |

One draw of Φ sits 0.114 from its 16-draw mean on held-out rows (at T1:
0.002), and the essence sits 0.136 from one draw, 0.084 from the 16-draw
mean. Handing the trained head the essence moved onto Φ's 16-draw mean drops
the fraction of (chunk, state) pairs with every output exact from 0.923 to
0.649, against 0.875 for the same distance in a random direction; rows
farther from Φ decode worse (0.965 nearest quartile, 0.882 farthest). Nothing
in Φ's own losses asks for exact decodability: the distance target saturates,
so the anchor can only be met at a point value prediction accepts where the
essence carries Φ there, and at 300k it does not. One seed, one checkpoint.

**79. Value prediction on Φ's own point makes Φ decodable and leaves vp
where it was: the anchor's pull toward an undecodable point is not what costs
this line its vp.** Finding 77's cell with the same vp head also decoding Φ
(`value_pred_phi`, `_fwd_loss`, `compressor/train.py`, at vp's weight), over a
T1 trained the same way (`runs/t1_anchor_vpphi_500k`: vp 99.9996%, partner
groups 0.0010–0.0226, aliasing 1.100 / 1.115, threshold grading 0.412 against
finding 76's 0.619), scored at its 300k checkpoint
(`runs/t2_len2_d512_s1000000_dep4_vp12_pool16_dist1.0_anchor1.0_vpphi_alu_writers_chain010_degen025_aim050_contrast025/ckpt_300k`),
40 ms/step against 33:

| at 300k | vp on Φ | finding 77 |
|---|---|---|
| vp exact (outputs depending on 3 inputs) | 95.87% (69.2%) | 95.78% (68.9%) |
| trained head handed the essence moved onto one draw of Φ, row-exact (random direction) | 0.940 → 0.881 (0.928) | 0.939 → 0.587 (0.829) |
| essence to Φ: one draw / 16-draw mean; Φ draw to its mean | 0.153 / 0.093; 0.128 | 0.136 / 0.084; 0.114 |
| `SLLI` / `SRLI` fold, equivalent / near-miss (target near-miss 1.165 / 1.065) | 0.298/1.018, 0.330/0.945 | 0.359/0.892, 0.352/0.795 |
| `ANDI` fold, equivalent / near-miss (target 0.550) | 0.141 / 0.459 | 0.141 / 0.511 |
| aliasing control / unrelated | 0.785 / 1.255 | 0.810 / 1.247 |

Φ's point is now as readable to the head as a random point at the same
distance from the essence, its near-miss distances sit closer to their
targets, and the essence sits no closer to Φ. Every run of the
expectation Φ is below finding 67's 98.10% at 300k, the companion-free
ones of finding 75 included (96.65%, 97.04%). One seed.

**80. Φ-only neighbours at 256 states: at 3M steps every probed class
collapses and the essence decodes the shift folds; vp trails the
fixed-record Φ's at equal rows seen, and the negation flip decodes at
56%.** Each real row brings 16 neighbours only Φ sees, recorded at the
row's own anchor states (`neighbour_edits`, `datagen/generate.py`,
octave-stratified immediate moves with powers of two, a quarter register
edits, comparison thresholds never moved; `Batch.nb_*`), their distance
targets computed in the generator at the canonical placement
(`pair_distance`, `datagen/compare.py`) and averaged apart from the
real-row pairs (`neighbour_distance_loss`); Φ reads 256 states per row, is
64 wide (`_ANCHOR_HIDDEN`), and is decoded by the vp head (finding 79); no
in-batch companions; 128 real rows per batch, learning rate 1.73·10⁻⁴,
warmup 30k, a 3M-step schedule. T1 `runs/t1_anchor_nb16_s256_b128` (1.5M
steps): vp 99.9998%, partner groups 0.0019–0.0240, aliasing 1.111 / 1.124,
threshold grading 0.296. Its essence follows Φ within 0.005 and grades
generic immediate gaps near their targets, but every power-of-two gap reads
0.59–0.67 whatever its size (`ADDI` 16 / 64 / 256 / 512: 0.59 / 0.66 / 0.64
/ 0.65 against targets 0.90–1.06). T2 over it,
`runs/t2_len2_d512_b128_s3000000_dep4_vp12_pool16_dist1.0_anchor1.0_nb16_s256_alu_writers_chain010_degen025_aim050`,
scored at 900k steps (`ckpt_900k`, the rows seen of finding 67's 300k) and
at 3M (`ckpt_3m`, the rows seen of its 1M). Steps 900k–3M drew their
instruction stream from generator seed 900000 (`resume_900k.json` in the
run directory), so no batch repeats one of the first 900k:

| | 900k | finding 79 | finding 67, 300k | 3M | finding 67, 1M |
|---|---|---|---|---|---|
| vp exact | 97.57% | 95.87% | 98.10% | 99.11% | 99.56% |
| — outputs depending on 3 / 2 / 1 / 0 inputs | 81.2 / 98.7 / 96.7 / 99.3% | 69.2% (3) | 73.5% (3) | 91.4 / 99.7 / 98.6 / 99.9% | 88.0 / 99.5 / 99.8 / 100% |
| `ANDI` / `SLLI` / `SRLI` fold, equivalent / near-miss | 0.235/0.543, 0.542/0.783, 0.510/0.781 | 0.141/0.459, 0.298/1.018, 0.330/0.945 | 0.106/0.728, 0.355/0.853, 0.296/0.739 | 0.133/0.498, 0.285/0.845, 0.226/0.820 | — |
| negation flip / doubling twice / add then subtract, equivalent | 0.079 / 0.180 / 0.184 | 0.167 / 0.121 / 0.064 | — | 0.054 / 0.137 / 0.069 | — |
| commutative swap on a shared operand | 0.107 | 0.077 | 0.021 | 0.090 | 0.007 |
| aliasing control / unrelated | 0.834 / 1.265 | 0.785 / 1.255 | 0.722 / 1.246 | 0.866 / 1.270 | 0.727 / 1.249 |

(`probes/frame_scorecard.py` on `runs/eval/t2_heldout64_len2.rvt`,
`probes/novel_equivalences.py`; binding exact on every chunk at both steps.
The finding 67 1M column comes from its own table, where these
novel-equivalence probes were not run.) At equal rows seen the three-input
outputs pass finding 67's and vp as a whole does not; the partner rewrites
sit at 0.0025–0.17 equivalent against 0.59–0.74 near-miss
(`probes/partner_chunks.py`).

Whether the essence lands on Φ's point and what each decodes (384 chunks
per class, anchor states drawn as in training, Φ averaged over 4 draws of
256 states; vp is the fraction of (chunk, state) pairs with every output
exact when the trained head is handed the essence, the essence moved onto
Φ's point, or moved as far in a random direction; the gradient cosine is
between vp's and the anchor's pulls on the encoder, `core.*`;
`probes/phi_agreement.py`):

| chunks | essence to Φ, 900k / 3M | vp essence / onto Φ / random, 900k | vp essence / onto Φ / random, 3M | cosine, 900k / 3M |
|---|---|---|---|---|
| `SLLI t,a,s1 ; SLLI t,t,s2` | 0.557 / 0.286 | 0.220 / 0.945 / 0.206 | 0.950 / 1.000 / 0.774 | +0.286 / −0.042 |
| `SRLI t,a,s1 ; SRLI t,t,s2` | 0.502 / 0.237 | 0.464 / 0.998 / 0.434 | 0.975 / 1.000 / 0.904 | +0.289 / +0.015 |
| `SUB t,a,b ; SUB t,x0,t` (negation flip) | 0.100 / 0.059 | 0.163 / 0.162 / 0.159 | 0.564 / 0.557 / 0.558 | +0.208 / −0.097 |
| natural held-out chunks | 0.133 / 0.097 | 0.962 / 0.929 / 0.956 | 0.985 / 0.980 / 0.969 | −0.080 / −0.009 |

On natural chunks Φ's spread between two draws is 0.071 at 256 states and
0.036 at 1,024, and the essence sits 0.086 from Φ at 1,024 states. The
two-instruction shift folds were undertrained at 900k: value prediction and
the anchor pulled the encoder the same way on them (cosines +0.29), Φ's
point already decoded them, and by 3M the essence has moved halfway to it
and decodes them 95–98%.

Two failures remain at 3M (`probes/flip_and_alias.py`, 384 chunks, 768
pairs):

- **The negation flip is evaluated imprecisely, not confused.** It is
  collapsed (0.054) and decodes at 56% whether the head is handed the
  essence or Φ's point, so the failure is the evaluator's, not the landing.
  It is exact on every state whose two inputs are equal (16% of states) and
  on 47.5% of the rest; no wrong answer is the sign-flipped a − b, a wrong
  answer has a median of 1 bit of 32 wrong (3 at the 90th percentile), and
  both spellings hand the head a and b at the same canonical positions. The
  one-instruction equivalent `SUB t,b,a` evaluates exactly on every state.
  It rose from 16% at 900k.
- **Φ places the aliasing control too close; the essence follows it.**
  Against their behavioral-distance targets the aliasing pairs sit at 1.051
  target, 0.843 Φ, 0.856 essence, short in every target band (Φ 0.83 where
  the target is 0.9–1.1), while unrelated pairs sit on theirs (1.254 target,
  1.259 Φ). The shortfall is specific to aliasing, not a compression of far
  pairs by the distance loss's weighting. On chunks of register-register
  instructions alone it is far smaller (Φ 0.99 against a target of 1.06),
  so it concentrates where the chunk also holds immediate and shift
  instructions. The control rose with training, 0.834 to 0.866.

One seed; four changes at once against finding 79 (neighbours, 256 states,
Φ width, batch size).

**81. Φ trained alone at widths 64 and 256 for 100k steps is too far from
converged to say whether width limits it.** Two Φs, one with finding 80's
64-wide relational layer and one with four such layers side by side (256
wide), each with its own fresh twelve-layer evaluator, trained on identical
batches by Φ's own losses only (the distance regression over batch pairs and
neighbours, and vp from Φ's point), the evaluator's input colours from finding
80's frozen 3M T2; 100k steps, learning rate 1.73·10⁻⁴ with a 3k-step warmup
and cosine decay. Scored on 384 chunks per kind, Φ averaged over 4 draws of
256 states; "exact" is the fraction of (chunk, state) pairs with every output
exact:

| chunks | exact, 64 wide | exact, 256 wide | finding 80's Φ |
|---|---|---|---|
| two independent immediate instructions | 4.2% | 6.5% | 72% |
| an immediate instruction beside a register-register one | 43% | 51% | ≈100% |
| one immediate instruction | 90% | 98.6% | ≈100% |

Both Φs sit about 0.63 from themselves between two draws of states, against
0.13–0.18 for finding 80's Φ on the same chunks. The wider Φ is better on
every kind of chunk rather than on two-immediate chunks in particular. One
seed; scratch scripts, not in the tree.

**82. At 3M steps, 85% of finding 80's vp failures lie in three chunk shapes
holding 13.7% of the scored values.** Every (row, output, state) value of
`runs/eval/t2_heldout64_len2.rvt` (100 batches, 4,831,360 values; finding
80's 3M checkpoint, 42,864 wrong), bucketed by the chunk's shape. *Composed*:
the second instruction reads the first's result. Otherwise *independent*, by
the two instructions' kinds — I an immediate ALU instruction (`ADDI`,
`SLTI`, `SLTIU`, `XORI`, `ORI`, `ANDI`), S a shift by an immediate, R
register-register — with two I instructions split by whether they share an
opcode; *same destination*: both write one register:

| shape | share of values | wrong | share of failures |
|---|---|---|---|
| independent II, same opcode | 1.42% | 22.8% | 36.5% |
| composed | 4.91% | 4.7% | 26.1% |
| independent II, different opcodes | 7.35% | 2.7% | 22.4% |
| independent IR | 31.16% | 0.22% | 7.7% |
| independent RR | 27.41% | 0.15% | 4.5% |
| independent IS | 8.61% | 0.26% | 2.5% |
| independent RS, SS; same destination | 19.13% | ≤ 0.07% | 0.3% |

In the training corpus (`instr_alu_writers_chain010_degen025_aim050_nb16.json`)
independent same-opcode immediate pairs are 2.24% of chunks (`ADDI` with
`ADDI` 0.47%), different-opcode ones 5.21%, composed chunks 13.2%; over 3M
steps of 128 rows that is about 8.6M same-opcode pairs.

**83. Two same-opcode immediates reach the written slots exactly, and the
model's own pool and evaluator forms can use them; the trained model does
not.** On independent pairs of one opcode, finding 80's 3M evaluator, handed
the essence, gets every output exact on 51% (`ADDI`), 55% (`XORI`), 66%
(`ORI`) and 63% (`ANDI`) of (chunk, state) pairs, against 79–98% for pairs
of two different opcodes. The failures are whole chunks (`ADDI` with `ADDI`:
32% of chunks exact at every state, 34% at none), a wrong answer's median
distance is 2–3 bits from the right outputs and 4–9 from those of the other
pairing of immediates with inputs, and handing the evaluator the two inputs in the opposite order
turns no failing chunk exact. Two such inputs tie on colour, which sees only
the wiring, and their canonical order then comes from comparing the
fingerprints as little-endian bytes (`_key`, `datagen/roles.py`), in effect
a hash of the immediates: the instruction with the smaller immediate comes
first in 50.5% of `ADDI` pairs.

Stage by stage, with every readout a twelve-layer residual network of the vp
head's form trained fresh on frozen features of the 3M model (Adam,
learning rate 3·10⁻⁴, one-cycle schedule), scored on held-out chunks; "both
exact" is the fraction of chunks with both 12-bit immediates read exactly,
matched to the two immediates in the cheaper order unless an order is named:

| features read | trained on | same opcode | different opcodes |
|---|---|---|---|
| the essence | 2M two-immediate chunks, 20 passes | 83.7% (`XORI` 78.8%, `ANDI` 82.3%, `ORI` 85.6%, `ADDI` 87.8%) | 99.92% |
| each written slot alone, its own immediate | 1M chunks, 20 passes | 99.99% | 100.00% |
| the written slots through a fresh pool of the model's form | 1M chunks, 20 passes | 99.87% | 99.95% |
| the same pool after a self-attention layer between the slots | 1M chunks, 20 passes | 99.71% | 99.82% |
| the slots through a fresh pool, same-opcode chunks only, in the canonical input order / numeric (big-endian) order / unordered | 1M chunks, 20 passes | 99.87% / 99.89% / 99.95% | — |

From the essence a single immediate instruction's immediate reads 99.99%.
The slots are the pool's input, each written register's value plus its
self-colour term (`_project_touched`, `compressor/model.py`). On the value
task itself — a fresh pool of the model's form and a fresh twelve-layer
evaluator on those frozen slots, same-opcode chunks only, each step drawing
fresh 32-bit input values in the canonical order and predicting both outputs
exactly, 2,048 chunks per step — every output is exact on 71% of held-out
(chunk, input values) cases at 4.9k steps, 95.6% at 9.8k, 99.46% at 49k and
99.80% at 98k: about 200M same-opcode examples, against the 8.6M finding 82
counts in the 3M run. Φ is not specific to these chunks: changing one
immediate moves Φ about as far short of its target on same-opcode pairs as
on different-opcode ones (by 16: 0.52 against 0.46, target 0.87), and a
readout of the immediates from Φ's point, trained on 393k chunks, reads 51%
of same-opcode pairs and 91% of different-opcode ones against 64% and 98%
from the essence of the same chunks. Scratch scripts, not in the tree.

**84. Fine-tuned 150k steps from the 3M T2: denser same-opcode data and
switching off the anchor each move same-opcode pairs a little; both together
cut their failures 7×, at a cost in collapse.** Every arm starts from
finding 80's 3M weights with a fresh optimizer, learning rate 5·10⁻⁵, 5k
warmup steps and cosine decay over 150k, 128 rows per batch, generator seed
5100000, otherwise finding 80's settings. The corpora: the 3M run's; the
same with `repeat: {rate: 0.5}`, which gives that fraction of chunks a later
instruction with an earlier one's opcode where the two share a format,
registers and immediate kept (`repeat_group`, `datagen/generate.py`), raising
same-opcode immediate pairs from 2.24% to 4.69% of chunks; and the *dense*
corpus,
`configs/instr_alu_writers_chain010_degen025_aim050_nb16_imm080_repeat060.json`
(immediate instructions 0.8 of the opcode mix, `repeat` 0.6): same-opcode
pairs 17.4%, different-opcode 7.1%, composed 12.9% (13.2% in the 3M run's),
register-register pairs 3.3%. *Anchor off* is `--anchor-weight 0`, which
removes three things at once (`compressor/train.py`, the loss assembly in
`train_compressor`): the anchor's pull, the evaluator's decoding of Φ's
point, and the distance regression on Φ, which then grades the essence. *Φ's
vp off* weights the evaluator's decoding of Φ's point by 0 and keeps the
other two (a trainer weight, not kept in the tree). Per-shape columns are
finding 82's buckets (% wrong); the last two are finding 80's commutative
swap on a shared operand and aliasing control:

| arm | same opcode | different opcodes | composed | RR | vp exact | shared-operand swap | aliasing |
|---|---|---|---|---|---|---|---|
| finding 80, 3M | 22.8 | 2.7 | 4.7 | 0.15 | 99.11% | 0.090 | 0.866 |
| control: the 3M run's corpus | — | — | — | — | 99.10% | 0.091 | 0.866 |
| `repeat` 0.5 | 21.6 | 3.2 | 4.8 | 0.16 | 99.09% | 0.100 | 0.865 |
| dense | 16.9 | 2.7 | 4.9 | 0.21 | 99.17% | 0.099 | 0.833 |
| dense, Φ's vp off | 13.6 | 2.2 | 4.9 | 0.20 | 99.29% | 0.099 | 0.834 |
| anchor off | 17.0 | 1.4 | 4.6 | 0.14 | 99.34% | 0.241 | 0.825 |
| dense, anchor off | 3.1 | 2.1 | 4.9 | 0.24 | 99.44% | 0.244 | 0.846 |

(`probes/frame_scorecard.py` and the per-shape breakdown on
`runs/eval/t2_heldout64_len2.rvt`; the control's evaluator on same-opcode
pairs moved from 57.4% to 57.6% of (chunk, state) pairs exact, its per-shape
breakdown not run.) Composed chunks hold at 4.6–4.9% in every arm; no arm
added composed examples. 150k steps add about 2.5M composed rows to the
roughly 51M the 3M run saw, and Φ's vp off runs too briefly from weights
trained with it for Φ to drift from what the evaluator reads, the failure
finding 78 measured. One seed; runs `runs/ft150k_from3m_*`.

**85. The dense corpus with the anchor on, fine-tuned 1M steps: same-opcode
failures fall 2.8× and keep falling; register-register pairs, scarce in that
corpus, get worse.** Finding 84's dense arm at 1M steps (cosine over 1M, all
else equal; `runs/ft1m_from3m_anchor1.0_imm080_repeat060`, checkpoints in
`ckpt_250k`, `ckpt_500k`, `ckpt_750k`), finding 82's buckets (% wrong):

| | 3M start | 250k | 500k | 750k | 1M |
|---|---|---|---|---|---|
| same opcode | 22.8 | 16.1 | 12.2 | 9.2 | 8.1 |
| different opcodes | 2.7 | 3.2 | 2.8 | 2.2 | 2.0 |
| composed | 4.7 | 5.7 | 5.4 | 5.0 | 4.9 |
| RR | 0.15 | 0.38 | 0.35 | 0.27 | 0.25 |
| vp exact | 99.11% | 99.01% | 99.16% | 99.29% | 99.35% |
| outputs depending on 3 inputs | 91.4% | 88.7% | 88.8% | 89.5% | 89.7% |
| shared-operand swap / aliasing | 0.090 / 0.866 | 0.107 / 0.826 | 0.111 / 0.827 | 0.108 / 0.828 | 0.108 / 0.829 |

Same-opcode pairs show no floor at 8.1% within the run; the slowing in its
last quarter coincides with the learning rate's decay to 10⁻⁶. One seed.

**86. Composed chunks fail as the evaluator's addition through a composed
value, the shape findings 21, 26 and 34 measured, and their accuracy tracks
rows seen.** On 30 batches of the held-out corpus, finding 85's 1M model
gets 3,726 of 66,048 composed-chunk values wrong (5.6%), checked against a
reference execution that agreed with every target. Nearly all are the second
instruction's output: wrong 39% of the time when `SUB` writes it, 23% for
`ADD` (together 41% of the failures), 10–16% for shifts and 33% for `XORI`,
which adds nothing itself and inherits an error in the intermediate; the
first instruction's own outputs barely fail. For an adding writer the rate
rises with the final addition's longest carry chain — 15% under 4 bits, about
50% at 4–23 bits. A wrong value has a median of 2 bits wrong (41% exactly
one, 70% at most three), leaning toward the low bits, and 94% of wrong
values match no other assignment of the chunk's input values to its input
registers. Outputs depending on three inputs track rows seen across this
line and its predecessors: 81.2% at 115M rows (finding 80's 900k), 88.0% and
91.4% at 384M (finding 67's 1M, finding 80's 3M), and 96.1% at 1.15B
(finding 61's 3M, a phase 16 model, 384 rows per batch, a corpus with
partner rows whose composed share was not measured). Scratch script, not in
the tree.
