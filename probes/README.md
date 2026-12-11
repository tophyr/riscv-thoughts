# Probes

Diagnostics that read a frozen checkpoint and answer one question each. None
train a model; the usage line in each docstring gives its arguments. Each
file's docstring is the authority on how to read its output — this index only
says which one to reach for.

How far to trust what a probe reports, and the ways a probe can mislead, are in
[METRICS.md](../METRICS.md) ("Probe methodology").

Run them with the venv active:

```bash
source .venv/bin/activate
python probes/frame_scorecard.py runs/<t2_dir> runs/<t1_dir>/encoder.pt runs/eval/t2_heldout64_len2.rvt
```

The scorecard reads its anchor states from the batches it scores, which must
be generated with `datagen --heldout-anchors`, so a score is at input states no
model trained on (METRICS.md).

| probe | the question it answers |
|---|---|
| `frame_scorecard.py` | **reach for this first** — one tier on the register frame: value prediction from the essence at held-out anchors (exact match, by writing opcode and input count) with a leak check that hands each output another chunk's essence, the emitted binding, and essence distance over the signature's equivalence classes (rename, reordering, dead-code insertion, commutative swaps with fresh and with shared operands) against an aliasing control and unrelated chunks; at T1, the partner groups — two spellings of one function, and a spelling against its contrast. `-` as the T2 directory scores a T1 alone on a `--rule single` corpus |
| `near_miss.py` | whether a T1's space is graded: essence distances of `ADDI` k vs k+d (generic gaps, and 512 to expose a code that reads the constant's bits), `ADD` vs `SUB`, `SLLI 3` vs `SLLI 4`, beside the target the behavioral distance term trains toward on the same pairs |
| `phi_agreement.py` | whether a T2's essence lands on the behaviour anchor Φ and whether the losses shaping it agree: Φ's noise and the essence's distance to Φ at 64 / 256 / 1,024 states, and per novel-equivalence class and on natural chunks the target, Φ and essence chords, the trained head's vp at the essence and moved onto Φ, and the vp·anchor gradient cosine on the encoder |
| `flip_and_alias.py` | two failures taken apart: whether the negation flip's (`SUB t,a,b ; SUB t,x0,t`) wrong evaluations are the sign-flipped a − b or near misses, split by whether its inputs are equal, against its one-instruction equivalent; and where Φ and the essence place the scorecard's aliasing control against their behavioral-distance targets, beside unrelated pairs at the same targets |
| `fresh_heads.py` | whether Φ's point is as decodable as the essence: fresh vp heads trained on a frozen T2, one reading the essence and one reading Φ (optionally averaged over draws), scored on held-out chunks; trains its own heads |
| `threshold_grading.py` | whether a T1 grades comparison thresholds: essence chords of `SLTI x,k` against `SLTI x,k+dk` split by whether a fixed witness value falls between them, their rank correlation with the true probability that an input falls between, and the same chords between Φ's points beside Φ's own noise |
| `target_vs_ideal.py` | how far the behavioral distance target the trainer builds sits from the reference distance d\* (`datagen/ideal.py`) on unrelated, near-miss and partner pairs of len-2 chunks; reads no model |
| `novel_equivalences.py` | whether a T2 collapses equivalences no named partner rewrite produces — AND/OR/shift folds, a negation flip, a doubling twice, an add then subtract — each against a near-miss with one immediate moved; every pair is checked on the emulator |
| `linear_lift.py` | how large an embedding must be for the ALU's operations to act on it exactly as matrices: the dimension of the smallest space of observables closed under them, at small word widths; reads no model |
| `operator_lift.py` | whether single instructions learned as linear operators on a learned value embedding compose: exact decoding through operator products at chain depths 1–3, and a fold's operator distance from its result against a near-miss; trains its own model |
| `pointer_order.py` | whether the essence depends on the order of a chunk's outputs: whether a near-miss that swaps two outputs' ranks under a fixed projection of their descriptions moves the essence further from its target than one that keeps them |
| `partner_chunks.py` | whether a T2 collapses two-instruction chunks computing one function: each chunk partner rewrite the generator draws, against a near-miss, and commutative swaps in naturally drawn chunks split by how the swapped instruction meets the other and by how many registers the chunk writes. Direct distances; every pair is checked on the emulator |
| `additive_fusion.py` | whether two chunks computing the same function land on the same point. Builds the chunks directly and takes a distance — no fitted readout — and asserts equivalence through the emulator. Add a family with a `combine`/`resplit`/`perturb` triple in `FAMILIES` |
| `write_position.py` | whether the essence depends on WHERE a chunk's write happens and on how many instructions it holds rather than on what it computes: moves one `ADDI` between step 1 and step 2 of the two-slot grid beside an inert x0 no-op, and compares the five spellings of the identity on one register (`ADDI r,r,0`, `ADD r,r,x0`, `ADDI r,r,k; ADDI r,r,-k`, the empty chunk). Direct distances, no fitted readout; the emulator checks every claimed equivalence |
| `swap_classes.py` | whether invariance to a commutative operand swap is structural or learned: four swap classes (fresh operands; destination overwriting a swapped source; a second instruction whose swapped operand already carries a rank, or is the first instruction's result), each encoded by the trained T1/T2 pair and by a randomly initialised pair of the same architecture. Float noise on the random pair is structural; a reduction from the random pair's distance is what training supplied |
