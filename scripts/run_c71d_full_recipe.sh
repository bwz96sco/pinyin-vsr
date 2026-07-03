#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

RUN_ID="${RUN_ID:-C71D_full_recipe_existing_architecture}"
OUT="${1:-runs/experiments/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026}"
C68C_ROOT="${C68C_ROOT:-$CAMPAIGN_ROOT/C68C_ctc_first_8k_to_full_scaling_run}"
C69B_ROOT="${C69B_ROOT:-$CAMPAIGN_ROOT/C69B_bn_freeze_layerwise}"
C71C_ROOT="${C71C_ROOT:-$CAMPAIGN_ROOT/C71C_kenlm_decode_c69b}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_ROOT/official_scale_splits_seed20260626/data}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-$C69B_ROOT/c69b_bn_freeze_layerwise_from_base/best_valid_checkpoint.pt}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
SHUFFLED_VALID_CSV="${SHUFFLED_VALID_CSV:-$SPLIT_ROOT/valid1959_shuffled_video.csv}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"
SHUFFLED_REFS_CSV="${SHUFFLED_REFS_CSV:-$SPLIT_ROOT/pinyin_refs_valid_shuffled_video.csv}"
C71C_GATE="${C71C_GATE:-$C71C_ROOT/gate_summary.json}"
C71C_SUMMARY="${C71C_SUMMARY:-$C71C_ROOT/c71c_lm_decode_summary.json}"
C71C_SELECTED_ENV="${C71C_SELECTED_ENV:-$C71C_ROOT/selected_config.env}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-20260629}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
EPOCHS="${EPOCHS:-20}"
LR="${LR:-0.0005}"
FRONTEND_LR="${FRONTEND_LR:-0.00005}"
ENCODER_BOTTOM_LR="${ENCODER_BOTTOM_LR:-0.0001}"
ENCODER_MIDDLE_LR="${ENCODER_MIDDLE_LR:-0.00025}"
ENCODER_TOP_LR="${ENCODER_TOP_LR:-0.0005}"
HEAD_LR="${HEAD_LR:-0.001}"
MTLALPHA="${MTLALPHA:-0.3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.10}"
MIN_LR_SCALE="${MIN_LR_SCALE:-0.01}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-5}"
EVAL_PROGRESS_EVERY="${EVAL_PROGRESS_EVERY:-250}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
MAX_VALID_EVAL_BATCHES="${MAX_VALID_EVAL_BATCHES:-0}"
MAX_TEST_EVAL_BATCHES="${MAX_TEST_EVAL_BATCHES:-0}"
TRAIN_DECODE_MODE="${TRAIN_DECODE_MODE:-ctc_greedy}"
TRAIN_BEAM_SIZE="${TRAIN_BEAM_SIZE:-5}"
TRAIN_CTC_WEIGHT="${TRAIN_CTC_WEIGHT:-0.3}"
EVAL_BEAM_SIZE_FALLBACK="${EVAL_BEAM_SIZE_FALLBACK:-5}"
C71D_EVAL_CTC_WEIGHT="${C71D_EVAL_CTC_WEIGHT:-0.3}"
LENGTH_BONUS="${LENGTH_BONUS:-0.0}"
MIN_SHUFFLED_PER="${MIN_SHUFFLED_PER:-0.95}"
REQUIRE_C71C_PASS="${REQUIRE_C71C_PASS:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
FORCE_POST_EVAL="${FORCE_POST_EVAL:-0}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\nbase_checkpoint=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$BASE_CHECKPOINT"

UV_RUN=("$UV" run python)
PRE_ARGS=(
  --output "$OUT/preflight_summary.json"
  --c71c-gate "$C71C_GATE"
  --c71c-selected-env "$C71C_SELECTED_ENV"
  --path "$UV"
  --path "$CNVSRC_ROOT"
  --path "$CONFIG"
  --path "$UNITS"
  --path "$DATA_ROOT"
  --path "$BASE_CHECKPOINT"
  --path "$TRAIN_CSV"
  --path "$VALID_CSV"
  --path "$SHUFFLED_VALID_CSV"
  --path "$REFS_CSV"
  --path "$SHUFFLED_REFS_CSV"
  --path code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py
  --path code/pinyin-vsr/scripts/summarize_c71d_full_recipe.py
)
if [[ "$REQUIRE_C71C_PASS" == "1" ]]; then
  PRE_ARGS+=(--require-c71c-pass)
fi

"${UV_RUN[@]}" code/pinyin-vsr/scripts/preflight_c71d_full_recipe.py "${PRE_ARGS[@]}"
if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  date -Iseconds > "$OUT/preflight_finished_at.txt"
  exit 0
fi

# shellcheck disable=SC1090
source "$C71C_SELECTED_ENV"
SELECTED_BEAM_SIZE="${SELECTED_BEAM_SIZE:-$EVAL_BEAM_SIZE_FALLBACK}"
SELECTED_LM_PATH="${SELECTED_LM_PATH:-}"
SELECTED_LM_WEIGHT="${SELECTED_LM_WEIGHT:-0.0}"
C71D_PRIMARY_DECODE_MODE="${C71D_PRIMARY_DECODE_MODE:-beam}"
C71D_PRIMARY_LM_PATH="${C71D_PRIMARY_LM_PATH:-$SELECTED_LM_PATH}"
C71D_PRIMARY_LM_WEIGHT="${C71D_PRIMARY_LM_WEIGHT:-$SELECTED_LM_WEIGHT}"
if [[ "$C71D_PRIMARY_DECODE_MODE" == "ctc_greedy" ]]; then
  C71D_PRIMARY_LM_PATH=""
  C71D_PRIMARY_LM_WEIGHT="0.0"
fi
if [[ -z "$SELECTED_LM_PATH" ]]; then
  SELECTED_LM_WEIGHT="0.0"
elif [[ ! -f "$SELECTED_LM_PATH" ]]; then
  echo "MISSING selected LM path: $SELECTED_LM_PATH"
  exit 2
fi
DIAGNOSTIC_LM_PATH="$SELECTED_LM_PATH"
DIAGNOSTIC_LM_WEIGHT="$SELECTED_LM_WEIGHT"
if [[ -n "$C71D_PRIMARY_LM_PATH" && ! -f "$C71D_PRIMARY_LM_PATH" ]]; then
  echo "MISSING C71D primary LM path: $C71D_PRIMARY_LM_PATH"
  exit 2
fi

TRAIN_DIR="$OUT/c71d_full_recipe_train"
mkdir -p "$TRAIN_DIR"
TRAIN_ARGS=(
  --cnvsrc-root "$CNVSRC_ROOT"
  --config-path "$CONFIG"
  --checkpoint-path "$BASE_CHECKPOINT"
  --units-path "$UNITS"
  --data-root "$DATA_ROOT"
  --train-csv "$TRAIN_CSV"
  --valid-csv "$VALID_CSV"
  --test-csv "$VALID_CSV"
  --refs-csv "$REFS_CSV"
  --output-dir "$TRAIN_DIR"
  --device "$DEVICE"
  --seed "$SEED"
  --batch-size "$BATCH_SIZE"
  --eval-batch-size "$EVAL_BATCH_SIZE"
  --epochs "$EPOCHS"
  --lr "$LR"
  --optimizer-profile c69_layerwise
  --frontend-lr "$FRONTEND_LR"
  --encoder-bottom-lr "$ENCODER_BOTTOM_LR"
  --encoder-middle-lr "$ENCODER_MIDDLE_LR"
  --encoder-top-lr "$ENCODER_TOP_LR"
  --head-lr "$HEAD_LR"
  --weight-decay "$WEIGHT_DECAY"
  --grad-clip "$GRAD_CLIP"
  --freeze-encoder-epochs 0
  --trainable-scope all
  --freeze-batchnorm
  --max-frames "$MAX_FRAMES"
  --frame-size "$FRAME_SIZE"
  --video-reader opencv
  --num-workers "$NUM_WORKERS"
  --augment-speed-perturb
  --augment-spatial-jitter 3
  --augment-horizontal-flip
  --augment-photometric 0.10
  --augment-temporal-mask 8
  --augment-debug-dir "$TRAIN_DIR/augment_debug_frames"
  --augment-debug-samples 16
  --decode-mode "$TRAIN_DECODE_MODE"
  --beam-size "$TRAIN_BEAM_SIZE"
  --ctc-weight "$TRAIN_CTC_WEIGHT"
  --length-bonus "$LENGTH_BONUS"
  --mtlalpha "$MTLALPHA"
  --eval-every-epochs 1
  --eval-progress-every "$EVAL_PROGRESS_EVERY"
  --lr-scheduler warmup_cosine
  --warmup-ratio "$WARMUP_RATIO"
  --min-lr-scale "$MIN_LR_SCALE"
  --early-stop-patience "$EARLY_STOP_PATIENCE"
  --save-best-checkpoint
  --save-eval-checkpoints
  --test-best-checkpoint
)
if [[ "$MAX_TRAIN_BATCHES" != "0" ]]; then
  TRAIN_ARGS+=(--max-train-batches "$MAX_TRAIN_BATCHES")
fi
if [[ "$MAX_VALID_EVAL_BATCHES" != "0" ]]; then
  TRAIN_ARGS+=(--max-valid-eval-batches "$MAX_VALID_EVAL_BATCHES")
fi
if [[ "$MAX_TEST_EVAL_BATCHES" != "0" ]]; then
  TRAIN_ARGS+=(--max-test-eval-batches "$MAX_TEST_EVAL_BATCHES")
fi

if [[ ! -f "$TRAIN_DIR/metrics.json" ]]; then
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py "${TRAIN_ARGS[@]}"
else
  echo "skip_existing_training $TRAIN_DIR/metrics.json"
fi

BEST_CHECKPOINT="$TRAIN_DIR/best_valid_checkpoint.pt"
run_eval() {
  local name="$1"
  local csv_path="$2"
  local refs_path="$3"
  local decode_mode="$4"
  local beam_size="$5"
  local ctc_weight="$6"
  local lm_path="$7"
  local lm_weight="$8"
  local run_dir="$OUT/$name"
  if [[ -f "$run_dir/metrics.json" && "$FORCE_POST_EVAL" != "1" ]]; then
    echo "skip_existing_eval $name"
    return 0
  fi
  mkdir -p "$run_dir"
  local args=(
    --cnvsrc-root "$CNVSRC_ROOT"
    --config-path "$CONFIG"
    --checkpoint-path "$BEST_CHECKPOINT"
    --units-path "$UNITS"
    --data-root "$DATA_ROOT"
    --train-csv "$TRAIN_CSV"
    --valid-csv "$VALID_CSV"
    --test-csv "$csv_path"
    --refs-csv "$refs_path"
    --output-dir "$run_dir"
    --device "$DEVICE"
    --seed "$SEED"
    --batch-size "$BATCH_SIZE"
    --eval-batch-size "$EVAL_BATCH_SIZE"
    --max-frames "$MAX_FRAMES"
    --frame-size "$FRAME_SIZE"
    --video-reader opencv
    --num-workers "$NUM_WORKERS"
    --mtlalpha "$MTLALPHA"
    --eval-only
    --decode-mode "$decode_mode"
    --beam-size "$beam_size"
    --ctc-weight "$ctc_weight"
    --length-bonus "$LENGTH_BONUS"
    --eval-progress-every "$EVAL_PROGRESS_EVERY"
  )
  if [[ "$MAX_TEST_EVAL_BATCHES" != "0" ]]; then
    args+=(--max-test-eval-batches "$MAX_TEST_EVAL_BATCHES")
  fi
  if [[ -n "$lm_path" ]]; then
    args+=(--lm-path "$lm_path" --lm-weight "$lm_weight")
  fi
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py "${args[@]}"
}

run_eval "c71d_best_valid_greedy" "$VALID_CSV" "$REFS_CSV" ctc_greedy "$SELECTED_BEAM_SIZE" "$C71D_EVAL_CTC_WEIGHT" "" "0.0"
run_eval "c71d_best_valid_beam_no_lm" "$VALID_CSV" "$REFS_CSV" beam "$SELECTED_BEAM_SIZE" "$C71D_EVAL_CTC_WEIGHT" "" "0.0"
run_eval "c71d_best_valid_beam_lm" "$VALID_CSV" "$REFS_CSV" beam "$SELECTED_BEAM_SIZE" "$C71D_EVAL_CTC_WEIGHT" "$DIAGNOSTIC_LM_PATH" "$DIAGNOSTIC_LM_WEIGHT"
run_eval "c71d_shuffled_selected_decode" "$SHUFFLED_VALID_CSV" "$SHUFFLED_REFS_CSV" beam "$SELECTED_BEAM_SIZE" "$C71D_EVAL_CTC_WEIGHT" "$DIAGNOSTIC_LM_PATH" "$DIAGNOSTIC_LM_WEIGHT"

"${UV_RUN[@]}" code/pinyin-vsr/scripts/summarize_c71d_full_recipe.py \
  --root "$OUT" \
  --train-dir "$TRAIN_DIR" \
  --c71c-summary "$C71C_SUMMARY" \
  --output-json "$OUT/c71d_full_recipe_summary.json" \
  --output-md "$OUT/c71d_full_recipe_summary.md" \
  --min-shuffled-per "$MIN_SHUFFLED_PER"

date -Iseconds > "$OUT/finished_at.txt"
