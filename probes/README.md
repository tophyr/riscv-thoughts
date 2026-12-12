# Probes

Scripts that each answer one question — almost all about a frozen model,
two about the training targets themselves. Unless its entry says otherwise,
a probe trains nothing; the usage line in each
docstring gives its arguments, and each docstring is the authority on how to
read its output — this index only says which one to reach for. How far to
trust what a probe reports, and the ways a probe can mislead, are in
[METRICS.md](../METRICS.md) ("Probe methodology").

Run them with the virtual environment active:

```bash
source .venv/bin/activate
python probes/frame_scorecard.py runs/<t2_dir> runs/<t1_dir>/encoder.pt runs/eval/t2_heldout64_len2.rvt
```

The scorecard reads its input states from the scoring corpus it is given,
which is generated with `datagen --heldout-anchors`, so its scores are at
input states no model trained on (METRICS.md, "vp").

| probe | the question it answers |
|---|---|
| `frame_scorecard.py` | **reach for this first** — one tier as a whole: vp exact match at unseen input states, by writing opcode and by input count, with the leak check; the binding's exactness; and essence distances over the equivalences that come out equal by construction (rename, reordering, dead code) and over commutative swaps of fresh and of shared operands, against the aliasing control and unrelated chunks. At T1, the partner groups — two spellings of one function, and a spelling against its contrast. `-` as the T2 directory scores a T1 alone, on a single-instruction scoring corpus |
| `near_miss.py` | whether a T1's space is graded: essence distances of `ADDI` with immediate k against k + d (gaps that are and are not powers of two), `ADD` against `SUB`, `SLLI` by 3 against by 4, beside the target distance for the same pairs |
| `phi_agreement.py` | whether a T2's essence lands on Φ and whether the losses shaping it agree: Φ's noise and the essence's distance to Φ at 64, 256 and 1,024 input states; and, for each kind `novel_equivalences.py` builds and for randomly drawn chunks, the target, Φ and essence distances, the evaluator's accuracy handed the essence and handed Φ's point, and whether vp's and the anchor's gradients on the encoder point the same way |
| `flip_and_alias.py` | two failures taken apart: whether subtract-then-negate's (`SUB t, a, b ; SUB t, x0, t`) wrong evaluations are the sign-flipped value or near misses, split by whether its two inputs are equal, against its one-instruction equivalent; and where Φ and the essence place the aliasing control against its behavioral distance, beside unrelated pairs at the same target |
| `fresh_heads.py` | whether Φ's point is as decodable as the essence: trains fresh evaluators on a frozen T2, one reading the essence and one reading Φ, and scores them on unseen chunks |
| `threshold_grading.py` | whether a T1 grades comparison thresholds: essence distances of `SLTI x, k` against `SLTI x, k + dk`, split by whether a witness state's value falls between them, their rank correlation with the probability that an input falls between, and the same between Φ's points beside Φ's own noise |
| `target_vs_ideal.py` | how far the trained distance target sits from the ideal distance d\* (`datagen/ideal.py`) on unrelated, near-miss and equivalent pairs of two-instruction chunks; reads no model |
| `novel_equivalences.py` | whether a T2 collapses equivalences that no partner-pair rewrite produces — two `ANDI`, `ORI` or shift instructions folded into one, subtract then negate, doubling twice, adding then subtracting — each against a near-miss with one immediate moved; every pair is checked on the emulator |
| `linear_lift.py` | how large a value embedding must be for every ALU operation to act on it exactly as a matrix, at small word widths; reads no model |
| `operator_lift.py` | whether single instructions learned as matrices on a learned value embedding compose: exact decoding through products of them at depths 1–3, and a fold's distance from its result against a near-miss; trains its own model |
| `pointer_order.py` | whether ordering a chunk's outputs by a fixed projection of their descriptions makes the essence jump when two outputs swap order — the reason the evaluator predicts a set (RISCV_DESIGN, "Value prediction") |
| `partner_chunks.py` | whether a T2 collapses two-instruction chunks computing one function: each partner-pair rewrite the generator can draw, against a near-miss, and commutative swaps in randomly drawn chunks, split by how the swapped instruction meets the other and by how many registers the chunk writes; every pair is checked on the emulator |
| `additive_fusion.py` | whether two chunks computing one result by different splits of their immediates land on one point, against a different result; builds the chunks directly and takes distances, no fitted readout; add a case to `FAMILIES` |
| `write_position.py` | whether the essence depends on *where* in the chunk a write happens, or on how many instructions it holds, rather than on what it computes: moves one `ADDI` between the first and second instruction position beside an instruction writing `x0`, and compares spellings of doing nothing to one register (`ADDI r, r, 0` in either position, `ADD r, r, x0`, `ADDI r, r, k ; ADDI r, r, −k`, the empty chunk); every equivalence is checked on the emulator |
| `swap_classes.py` | whether invariance to a commutative swap is built in or learned: four kinds of swap (fresh operands; a destination overwriting a swapped source; a second instruction whose swapped operand was read earlier in the chunk, or is the first instruction's result), each encoded by the trained models and by untrained ones of the same shape — a distance at rounding noise on the untrained models is built in, a reduction from their distance is what training supplied |
