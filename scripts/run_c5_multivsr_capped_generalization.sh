#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5_multivsr_capped_generalization}"
UV="${UV:-$HOME/.local/bin/uv}"
UV_RUN=("$UV" run --python .venv-avhubert/bin/python --with configargparse --with linear-attention-transformer --with transformers --with decord --with einops)

MULTIVSR_ROOT="${MULTIVSR_ROOT:-code/worktrees/multivsr}"
MODEL_CHECKPOINT="${MODEL_CHECKPOINT:-models/multivsr/model.pth}"
FEATURE_CHECKPOINT="${FEATURE_CHECKPOINT:-models/multivsr/feature_extractor.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
LABEL_DIR="$DATA_ROOT/chinese_lips_pinyin"
TRAIN_CSV="${TRAIN_CSV:-$LABEL_DIR/train.csv}"
VALID_CSV="${VALID_CSV:-$LABEL_DIR/valid.csv}"
TEST_CSV="${TEST_CSV:-$LABEL_DIR/test.csv}"

mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$MULTIVSR_ROOT" "$MODEL_CHECKPOINT" "$FEATURE_CHECKPOINT" "$MANIFEST_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

run_variant() {
  local name="$1"
  local train_n="$2"
  local valid_n="$3"
  local test_n="$4"
  local epochs="$5"
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_multivsr_pinyin_ctc.py \
    --multivsr-root "$MULTIVSR_ROOT" \
    --model-checkpoint "$MODEL_CHECKPOINT" \
    --feature-checkpoint "$FEATURE_CHECKPOINT" \
    --manifest-root "$MANIFEST_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$TEST_CSV" \
    --output-dir "$dir" \
    --device cuda \
    --seed 20260625 \
    --max-train-samples "$train_n" \
    --max-valid-samples "$valid_n" \
    --max-test-samples "$test_n" \
    --batch-size 1 \
    --eval-batch-size 1 \
    --epochs "$epochs" \
    --lr 0.0008 \
    --weight-decay 0.00001 \
    --max-frames 160 \
    --num-workers 0 \
    --cache-videos \
    --head-type bigru \
    --head-hidden-dim 512 \
    --head-dropout 0.2 \
    --blank-bias -2.0 \
    --save-best-checkpoint \
    --test-best-checkpoint \
    --success-per 0.50 \
    --success-short-hyp-rate 0.50 \
    --disable-collapse-stop 2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

run_variant capped512_multivsr_frozen_bigru 512 128 128 30

date -Iseconds > "$OUT/finished_at.txt"
