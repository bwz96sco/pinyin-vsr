#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4e_roi_repair_or_stronger_model_route}"
UV="${UV:-$HOME/.local/bin/uv}"
UV_RUN=("$UV" run --with omegaconf --with hydra-core --with python_speech_features)
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-avhubert-preprocess-redesign/R50_roi_capped_manifest}"
AVHUBERT_ROOT="${AVHUBERT_ROOT:-code/worktrees/av_hubert}"
CHECKPOINT="${CHECKPOINT:-models/avhubert/base_lrs3_iter5.pt}"

mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

TRAIN_CSV="$MANIFEST_ROOT/cnvsrc_data/chinese_lips_pinyin/train.csv"
VALID_CSV="$MANIFEST_ROOT/cnvsrc_data/chinese_lips_pinyin/valid.csv"
TEST_CSV="$MANIFEST_ROOT/cnvsrc_data/chinese_lips_pinyin/test.csv"
for path in "$MANIFEST_ROOT" "$AVHUBERT_ROOT" "$CHECKPOINT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

broken_links="$(find -L "$MANIFEST_ROOT" -path "*/video/*.mp4" -type l 2>/dev/null | wc -l | tr -d ' ')"
if [[ "$broken_links" != "0" ]]; then
  printf "BROKEN_ROI_SYMLINKS %s\n" "$broken_links" | tee -a "$OUT/preflight.log"
  exit 3
fi

COMMON=(
  --avhubert-root "$AVHUBERT_ROOT"
  --checkpoint-path "$CHECKPOINT"
  --manifest-root "$MANIFEST_ROOT"
  --device cuda
  --seed 20260625
  --num-workers 0
  --cache-videos
  --head-type bigru
  --head-hidden-dim 768
  --head-dropout 0.2
  --encoder-mode unfreeze_last_4
  --lr 0.0005
  --head-lr 0.0005
  --encoder-lr 0.00001
  --weight-decay 0.00001
  --grad-clip 5.0
  --max-frames 220
  --frame-size 88
  --save-best-checkpoint
  --test-best-checkpoint
  --disable-collapse-stop
  --success-short-hyp-rate 0.50
)

run_probe() {
  local dir="$OUT/probe_roi_bigru_unfreeze_last4"
  mkdir -p "$dir"
  printf "START probe_roi_bigru_unfreeze_last4 %s\n" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_avhubert_trainability.py \
    "${COMMON[@]}" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$TRAIN_CSV" \
    --test-csv "$TRAIN_CSV" \
    --max-train-samples 2 \
    --max-valid-samples 2 \
    --max-test-samples 2 \
    --batch-size 1 \
    --eval-batch-size 1 \
    --epochs 1 \
    --probe-only \
    --output-dir "$dir" 2>&1 | tee "$dir/probe.log"
  printf "DONE probe_roi_bigru_unfreeze_last4 %s\n" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

run_variant() {
  local name="$1"
  local train_csv="$2"
  local valid_csv="$3"
  local test_csv="$4"
  local train_n="$5"
  local valid_n="$6"
  local test_n="$7"
  local epochs="$8"
  local success_per="$9"
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_avhubert_trainability.py \
    "${COMMON[@]}" \
    --train-csv "$train_csv" \
    --valid-csv "$valid_csv" \
    --test-csv "$test_csv" \
    --max-train-samples "$train_n" \
    --max-valid-samples "$valid_n" \
    --max-test-samples "$test_n" \
    --batch-size 1 \
    --eval-batch-size 1 \
    --epochs "$epochs" \
    --success-per "$success_per" \
    --output-dir "$dir" 2>&1 | tee "$dir/train.log"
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

run_probe
run_variant same64_roi_bigru_unfreeze_last4 "$TRAIN_CSV" "$TRAIN_CSV" "$TRAIN_CSV" 64 64 64 40 0.05

same64_verdict="$(metric_field "$OUT/same64_roi_bigru_unfreeze_last4/metrics.json" verdict)"
same64_per="$(metric_field "$OUT/same64_roi_bigru_unfreeze_last4/metrics.json" per)"
if [[ "$same64_verdict" != "pass" ]]; then
  printf "STOP after same64: verdict=%s per=%s\n" "$same64_verdict" "$same64_per" | tee -a "$OUT/runner.log"
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
fi

run_variant capped512_roi_bigru_unfreeze_last4 "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" 512 256 256 40 0.50

date -Iseconds > "$OUT/finished_at.txt"
