#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4i_multivsr_import_probe_tiny_trainfit}"
UV="${UV:-$HOME/.local/bin/uv}"
UV_RUN=("$UV" run --python .venv-avhubert/bin/python --with configargparse --with linear-attention-transformer --with transformers --with decord --with einops)

MULTIVSR_ROOT="${MULTIVSR_ROOT:-code/worktrees/multivsr}"
MODEL_CHECKPOINT="${MODEL_CHECKPOINT:-models/multivsr/model.pth}"
FEATURE_CHECKPOINT="${FEATURE_CHECKPOINT:-models/multivsr/feature_extractor.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
LABEL_DIR="$DATA_ROOT/chinese_lips_pinyin"
TRAIN_CSV="${TRAIN_CSV:-$LABEL_DIR/train.csv}"
VALID_CSV="${VALID_CSV:-$LABEL_DIR/train.csv}"
TEST_CSV="${TEST_CSV:-$LABEL_DIR/train.csv}"

mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$MULTIVSR_ROOT" "$MODEL_CHECKPOINT" "$FEATURE_CHECKPOINT" "$MANIFEST_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

run_import_probe() {
  local dir="$OUT/import_probe_cpu"
  mkdir -p "$dir"
  printf "START import_probe_cpu %s\n" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/probe_multivsr_import.py \
    --multivsr-root "$MULTIVSR_ROOT" \
    --model-checkpoint "$MODEL_CHECKPOINT" \
    --feature-checkpoint "$FEATURE_CHECKPOINT" \
    --data-root "$DATA_ROOT" \
    --manifest-csv "$TRAIN_CSV" \
    --output-dir "$dir" \
    --device cpu \
    --sample-index 0 \
    --max-frames 8 2>&1 | tee "$dir/import_probe.log"
  printf "DONE import_probe_cpu %s\n" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

run_trainfit() {
  local name="$1"
  local samples="$2"
  local epochs="$3"
  local success_per="$4"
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
    --max-train-samples "$samples" \
    --max-valid-samples "$samples" \
    --max-test-samples "$samples" \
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
    --success-per "$success_per" \
    --success-short-hyp-rate 0.05 \
    --disable-collapse-stop 2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

metric_field() {
  local metrics="$1"
  local field="$2"
  "${UV_RUN[@]}" python - "$metrics" "$field" <<'PY'
import json
import sys

payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
value = payload.get(sys.argv[2])
print("" if value is None else value)
PY
}

run_import_probe
run_trainfit same16_multivsr_frozen_bigru 16 30 0.05

same16_verdict="$(metric_field "$OUT/same16_multivsr_frozen_bigru/metrics.json" verdict)"
same16_per="$(metric_field "$OUT/same16_multivsr_frozen_bigru/metrics.json" per)"
if [[ "$same16_verdict" != "pass" ]]; then
  printf "STOP after same16: verdict=%s per=%s\n" "$same16_verdict" "$same16_per" | tee -a "$OUT/runner.log"
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
fi

run_trainfit same64_multivsr_frozen_bigru 64 50 0.05

date -Iseconds > "$OUT/finished_at.txt"
