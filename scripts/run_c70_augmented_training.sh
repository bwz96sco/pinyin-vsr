#!/usr/bin/env bash
set -euo pipefail

RUN_ID="C70_augmented_training"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SEED="${SEED:-20260626}"
C68C_OUT="${C68C_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_OUT/official_scale_splits_seed${SEED}}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-$C68C_OUT/scale30341_from_scale16k_best/best_valid_checkpoint.pt}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-6}"
CAL_CTC_TEMPERATURE="${CAL_CTC_TEMPERATURE:-0.8}"
CAL_CTC_BLANK_PENALTY="${CAL_CTC_BLANK_PENALTY:-0.0}"
CAL_CTC_PINYIN_BONUS="${CAL_CTC_PINYIN_BONUS:-0.5}"
CAL_CTC_EOS_PENALTY="${CAL_CTC_EOS_PENALTY:-0.0}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\nbase_checkpoint=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$BASE_CHECKPOINT"

UV_RUN=("$UV" run python)
TRAINFULL="$SPLIT_ROOT/data/train30341.csv"
VALID="$SPLIT_ROOT/data/valid1959.csv"
VALID_SHUFFLED="$SPLIT_ROOT/data/valid1959_shuffled_video.csv"
REFS="$SPLIT_ROOT/data/pinyin_refs_c68c.csv"
SHUFFLED_REFS="$SPLIT_ROOT/data/pinyin_refs_valid_shuffled_video.csv"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$BASE_CHECKPOINT" "$TRAINFULL" "$VALID" "$VALID_SHUFFLED" "$REFS" "$SHUFFLED_REFS" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

run_eval() {
  local name="$1"
  local checkpoint="$2"
  local csv_path="$3"
  local refs_path="$4"
  local temperature="${5:-1.0}"
  local blank_penalty="${6:-0.0}"
  local pinyin_bonus="${7:-0.0}"
  local eos_penalty="${8:-0.0}"
  local run_dir="$OUT/$name"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAINFULL" \
    --valid-csv "$VALID" \
    --test-csv "$csv_path" \
    --refs-csv "$refs_path" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --mtlalpha 1.0 \
    --eval-only \
    --decode-mode ctc_greedy \
    --ctc-temperature "$temperature" \
    --ctc-blank-penalty "$blank_penalty" \
    --ctc-pinyin-bonus "$pinyin_bonus" \
    --ctc-eos-penalty "$eos_penalty" \
    --eval-progress-every 250
}

TRAIN_DIR="$OUT/c70_augmented_from_base"
mkdir -p "$TRAIN_DIR"
PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$BASE_CHECKPOINT" \
  --units-path "$UNITS" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAINFULL" \
  --valid-csv "$VALID" \
  --test-csv "$VALID" \
  --refs-csv "$REFS" \
  --output-dir "$TRAIN_DIR" \
  --device "$DEVICE" \
  --seed "$SEED" \
  --batch-size "$BATCH_SIZE" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --lr 0.000001 \
  --optimizer-profile c69_layerwise \
  --frontend-lr 0.000001 \
  --encoder-bottom-lr 0.000001 \
  --encoder-middle-lr 0.000005 \
  --encoder-top-lr 0.00002 \
  --head-lr 0.00001 \
  --weight-decay 0.03 \
  --grad-clip 5.0 \
  --freeze-encoder-epochs 0 \
  --trainable-scope all \
  --freeze-batchnorm \
  --max-frames "$MAX_FRAMES" \
  --frame-size "$FRAME_SIZE" \
  --video-reader opencv \
  --num-workers "$NUM_WORKERS" \
  --augment-speed-perturb \
  --augment-spatial-jitter 3 \
  --augment-horizontal-flip \
  --augment-photometric 0.10 \
  --augment-temporal-mask 8 \
  --augment-debug-dir "$TRAIN_DIR/augment_debug_frames" \
  --augment-debug-samples 16 \
  --decode-mode ctc_greedy \
  --mtlalpha 1.0 \
  --eval-every-epochs 1 \
  --eval-progress-every 250 \
  --lr-scheduler warmup_cosine \
  --warmup-ratio 0.05 \
  --min-lr-scale 0.10 \
  --early-stop-patience 2 \
  --save-best-checkpoint \
  --save-eval-checkpoints \
  --test-best-checkpoint

run_eval "c70_valid_shuffled_video_greedy" "$TRAIN_DIR/best_valid_checkpoint.pt" "$VALID_SHUFFLED" "$SHUFFLED_REFS"
run_eval "c70_best_calibrated_valid" "$TRAIN_DIR/best_valid_checkpoint.pt" "$VALID" "$REFS" "$CAL_CTC_TEMPERATURE" "$CAL_CTC_BLANK_PENALTY" "$CAL_CTC_PINYIN_BONUS" "$CAL_CTC_EOS_PENALTY"

"${UV_RUN[@]}" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
main = out / "c70_augmented_from_base" / "metrics.json"
shuf = out / "c70_valid_shuffled_video_greedy" / "metrics.json"
cal = out / "c70_best_calibrated_valid" / "metrics.json"
metrics = json.loads(main.read_text(encoding="utf-8")) if main.exists() else {}
shuffled = json.loads(shuf.read_text(encoding="utf-8")) if shuf.exists() else {}
calibrated = json.loads(cal.read_text(encoding="utf-8")) if cal.exists() else {}
best = {
    "name": "c70_augmented_from_base",
    "eval_view": "primary_greedy",
    "valid_per": metrics.get("per"),
    "best_valid_per": metrics.get("best_valid_per"),
    "checkpoint_path": metrics.get("best_checkpoint_path"),
    "shuffled_valid_per": shuffled.get("per"),
    "visual_margin": None if metrics.get("per") is None or shuffled.get("per") is None else shuffled.get("per") - metrics.get("per"),
}
best_calibrated = {
    "name": "c70_best_calibrated_valid",
    "eval_view": "secondary_calibrated",
    "valid_per": calibrated.get("per"),
    "short_hypothesis_rate": calibrated.get("short_hypothesis_rate"),
    "mean_hyp_ref_length_ratio": calibrated.get("mean_hyp_ref_length_ratio"),
    "invalid_pinyin_token_rate": calibrated.get("invalid_pinyin_token_rate"),
}
summary = {
    "run_id": "C70_augmented_training",
    "status": "passed_valid_gate" if best.get("valid_per") is not None and float(best["valid_per"]) < 0.70 else "completed_no_gate",
    "gate_valid_per": 0.70,
    "best": best,
    "best_calibrated": best_calibrated,
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
