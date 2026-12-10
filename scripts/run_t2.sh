#!/bin/bash
# Train ONE T2 cell and score it. Every knob is an env var with the adopted
# config as its default, so a cell is named by what it changes:
#
#   LEN=2 GEN_SEED=7 TAG=s7 bash scripts/run_t2.sh
#   CONFIG=configs/instr_alu_writers.json bash scripts/run_t2.sh
#
# The equivariant core's settings are not knobs: register slots are seeded
# from their structural colour in the chunk's dataflow graph and the pool reads
# the written slots only. Those are the only values any tier uses.
#
# The run directory encodes the knobs, so two cells that differ in any of them
# cannot overwrite each other; TAG separates a re-run of an already-recorded
# cell from the record itself.
#
# Scored on vp (encode-upward fidelity), the binding heads, the GVN collapse
# rows, and the vp error crossed with dataflow depth — a vp win that craters
# GVN or the deep slots is a regression, not a result.
set -u
cd /home/tophy/Projects/riscv-thoughts
source .venv/bin/activate
D=/home/tophy/Projects/riscv-thoughts/logs
# The frozen lower tier. A T2 checkpoint is only interchangeable with others
# trained on the SAME T1, so a cell that changes this must be named for it.
T1=${T1:-runs/t1_anchor_nb16_s256_b128/encoder.pt}
# VP = vp-head hidden layers (residual blocks with LayerNorm). The head must
# EVALUATE the chunk's function at the anchor points, so its capacity is a
# confound in every vp number (METRICS.md). Cells are compared at equal rows
# seen (steps × BATCH): STEPS=3000000 at BATCH=128 is the 1M-step schedule at
# 384 rows that earlier cells were judged at (EXPERIMENT_LOG, finding 39).
LEN=${LEN:-2} DOUT=${DOUT:-512} STEPS=${STEPS:-3000000} OC=${OC:-4} VP=${VP:-12}
NPOOL=${NPOOL:-16}
# Real rows per batch, and the learning rate and warmup scaled with it from
# 3e-4 and 10k steps at 384 rows. Each row brings its Φ-only neighbours (the
# config's `neighbours` block), whose memory sets the batch size: 128 fits a
# 24 GiB card (EXPERIMENT_LOG, "The behaviour anchor", finding 80).
BATCH=${BATCH:-128} LR=${LR:-1.73e-4} WARMUP=${WARMUP:-30000}
# Weight of the behavioral distance term (0 = off). With the anchor on it
# grades Φ; with it off, the essence.
DIST=${DIST:-1.0}
# Weight of the behaviour anchor (0 = off): the essence pulled to Φ, a learned
# function of the chunk's behaviour at its own anchor states.
ANCHOR=${ANCHOR:-1.0}
# Generation runs on odin's pool (REMOTE_GEN workers, LOCAL_GEN local ones
# beside it, PORT its link): a 20 ms step needs about 50 batches/s. With
# REMOTE_GEN= (empty) it runs locally on GEN workers instead.
GEN=${GEN:-26}
REMOTE_GEN=${REMOTE_GEN:-96} LOCAL_GEN=${LOCAL_GEN:-24} PORT=${PORT:-6464}
# The corpus is ONE file: opcode mix, exclude_x0_dest, and the invalidity /
# chain / degenerate / aim / neighbours blocks all live in it, and no flag can
# override any of them. A sweep over corpus composition is therefore a config
# per arm, and the run directory is named after the config so two arms cannot
# collide.
CONFIG=${CONFIG:-configs/instr_alu_writers_chain010_degen025_aim050_nb16.json}
# The instruction-stream seed. Re-running a cell without changing it redraws
# the SAME corpus and measures initialization variance only, so a replicate
# needs GEN_SEED (METRICS.md, null interventions).
GEN_SEED=${GEN_SEED:-0}
# Distinguishes a re-run of an already-recorded cell (the run dir is otherwise a
# pure function of the knobs, so it would silently overwrite it).
TAG=${TAG:-}
CORPUS_SLUG=$(basename "$CONFIG" .json); CORPUS_SLUG=${CORPUS_SLUG#instr_}

# Generation: local workers, or with REMOTE_GEN set, odin's pool through
# multinode_gen.sh (LOCAL_GEN local workers beside it).
generate() {
  if [ -n "$REMOTE_GEN" ]; then
    RULE="cap=$LEN" CONFIG="$CONFIG" GEN_SEED="$GEN_SEED" PORT="$PORT" BATCH_SIZE="$BATCH" \
      REMOTE_GEN="$REMOTE_GEN" LOCAL_GEN="$LOCAL_GEN" \
      ./multinode_gen.sh "$STEPS" 2> "$D/gen_${OUT}.log"
  else
    python -m datagen --rule "cap=$LEN" --batch-size "$BATCH" --n-states 8 \
      --config "$CONFIG" --seed "$GEN_SEED" --gen-count "$GEN" \
      --count "$STEPS" 2> "$D/gen_${OUT}.log"
  fi
}

cell() {
  local DIST_SLUG=; [ "$DIST" != 0 ] && DIST_SLUG=_dist${DIST}
  local ANCHOR_SLUG=; [ "$ANCHOR" != 0 ] && ANCHOR_SLUG=_anchor${ANCHOR}
  local OUT=t2_len${LEN}_d${DOUT}_b${BATCH}_s${STEPS}_dep${OC}_vp${VP}_pool${NPOOL}${DIST_SLUG}${ANCHOR_SLUG}${TAG:+_$TAG}_${CORPUS_SLUG}
  # A re-run with the same knobs after a code change would overwrite the
  # recorded cell; name it with TAG instead.
  [ -f "runs/$OUT/t2.pt" ] && { echo "runs/$OUT already holds a t2.pt; pass TAG=<name>"; return 1; }
  echo "######## $(date '+%m-%d %H:%M:%S')  -> $OUT"
  # What the run trained on, recorded before it starts: hparams.json is the
  # trainer's own arguments and says nothing about the data. The config's
  # contents are copied in, so editing the file later cannot rewrite history.
  local GENERATOR="datagen --gen-count $GEN"
  [ -n "$REMOTE_GEN" ] && GENERATOR="multinode_gen.sh REMOTE_GEN=$REMOTE_GEN LOCAL_GEN=$LOCAL_GEN"
  python scripts/record_corpus.py "runs/$OUT" --config "$CONFIG" \
    --rule "cap=$LEN" --batch-size "$BATCH" --n-states 8 \
    --gen-seed "$GEN_SEED" --count "$STEPS" \
    --generator "$GENERATOR" || return 1
  # The exact code the run trains with, so it can be scored or resumed after
  # the tree moves on: the diff against HEAD and every untracked source file.
  { git rev-parse HEAD; git diff HEAD; } > "runs/$OUT/code.patch"
  git ls-files --others --exclude-standard -z | tar czf "runs/$OUT/code_untracked.tgz" --null -T -
  generate | python scripts/train_t2_encoder.py --t1-model "$T1" \
      --d-out "$DOUT" --d-event 16 --op-cell-depth "$OC" --vp-head-depth "$VP" \
      --n-pool-heads "$NPOOL" --route binding --distance-weight "$DIST" \
      --anchor-weight "$ANCHOR" --n-steps "$STEPS" --lr "$LR" --warmup-steps "$WARMUP" \
      --out-dir "$OUT" \
      > "$D/t2_${OUT}.log" 2>&1
  local RC=$?
  if [ ! -f "runs/$OUT/t2.pt" ]; then
    echo "   FAILED rc=$RC"; tail -12 "$D/t2_${OUT}.log"; return 1
  fi
  echo "   final: $(grep "step $STEPS " "$D/t2_${OUT}.log" | tail -1)"
  echo "   --- binding + GVN (eval.py) ---"
  # --gvn-chunk-len must match the cell's chunk length: gvn_collapse builds its
  # OWN pairs and defaults to 4, so a len=2 cell would otherwise be scored
  # entirely out of distribution.
  python scripts/eval.py --t1-model "$T1" --t2 "runs/$OUT" \
      --t2-corpus "$EVAL" --route binding --max-batches 20 \
      --gvn-chunk-len "$LEN" 2>&1 \
    | grep -vE "Warning|readline|history" | sed 's/^/   /'
  # The criterion is exact 32-bit match of the per-slot evaluator at held-out
  # anchors, with the binding and the collapse classes the structural
  # signature defines; per-bit flatters a broken subset (96% per-bit has been
  # 74% exact).
  echo "   --- frame scorecard: vp per written slot, binding, collapse ---"
  python probes/frame_scorecard.py "runs/$OUT" "$T1" "$EVAL" 100 2000 2>&1 \
    | grep -vE "Warning|readline|history" | sed 's/^/   /'
}

# One shared held-out corpus so every cell is scored on identical data, at all
# 64 states of the fixed held-out anchor set no model trains on: with fewer, one
# hard value pair decides a whole bucket. It is drawn from the UNMODIFIED
# writers corpus whatever a cell trained on, because a cell that raised the
# density of some chunk shape has to be graded on the population the model will
# actually meet, not on its own training mix.
EVAL=runs/eval/t2_heldout64_len${LEN}.rvt
if [ ! -f "$EVAL" ]; then
  mkdir -p runs/eval
  echo "generating shared eval corpus..."
  python -m datagen --rule "cap=$LEN" --batch-size 384 --n-states 64 \
      --heldout-anchors --config configs/instr_alu_writers.json --count 100 \
      > "$EVAL.part" 2>/dev/null && mv "$EVAL.part" "$EVAL"
fi

cell
echo "######## COMPLETE $(date '+%m-%d %H:%M:%S') ########"
