#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026}"
C68C_ROOT="${C68C_ROOT:-$CAMPAIGN_ROOT/C68C_ctc_first_8k_to_full_scaling_run}"
C69B_ROOT="${C69B_ROOT:-$CAMPAIGN_ROOT/C69B_bn_freeze_layerwise}"
C71C_ROOT="${C71C_ROOT:-$CAMPAIGN_ROOT/C71C_kenlm_decode_c69b}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_ROOT/official_scale_splits_seed20260626/data}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG_PATH="${CONFIG_PATH:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
DATA_ROOT="${DATA_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data}"
UNITS_PATH="${UNITS_PATH:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer/pinyin_units.txt}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
SHUFFLED_VALID_CSV="${SHUFFLED_VALID_CSV:-$SPLIT_ROOT/valid1959_shuffled_video.csv}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$C69B_ROOT/c69b_bn_freeze_layerwise_from_base/best_valid_checkpoint.pt}"
GREEDY_METRICS="${GREEDY_METRICS:-$C69B_ROOT/c69b_bn_freeze_layerwise_from_base/metrics.json}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-0}"
EVAL_PROGRESS_EVERY="${EVAL_PROGRESS_EVERY:-250}"
BEAM_SIZES="${BEAM_SIZES:-5}"
LM_WEIGHTS="${LM_WEIGHTS:-0.1 0.3}"
LM_ORDERS="${LM_ORDERS:-3 5}"
CTC_WEIGHT="${CTC_WEIGHT:-1.0}"
LENGTH_BONUS="${LENGTH_BONUS:-0.0}"
DEVICE="${DEVICE:-cuda}"
MIN_SHUFFLED_PER="${MIN_SHUFFLED_PER:-0.95}"

mkdir -p "$C71C_ROOT/logs"

uv run python code/pinyin-vsr/scripts/build_pinyin_lm.py \
  --train-csv "$TRAIN_CSV" \
  --units-path "$UNITS_PATH" \
  --output-dir "$C71C_ROOT/lm" \
  --orders $LM_ORDERS \
  | tee "$C71C_ROOT/logs/lm_build.log"

run_eval() {
  local name="$1"
  local csv_path="$2"
  local beam_size="$3"
  local lm_path="$4"
  local lm_weight="$5"
  local output_dir="$C71C_ROOT/$name"
  if [[ -f "$output_dir/metrics.json" ]]; then
    echo "skip_existing $name"
    return 0
  fi
  mkdir -p "$output_dir"
  local args=(
    --cnvsrc-root "$CNVSRC_ROOT"
    --config-path "$CONFIG_PATH"
    --checkpoint-path "$CHECKPOINT_PATH"
    --units-path "$UNITS_PATH"
    --data-root "$DATA_ROOT"
    --train-csv "$TRAIN_CSV"
    --valid-csv "$VALID_CSV"
    --test-csv "$csv_path"
    --output-dir "$output_dir"
    --refs-csv "$REFS_CSV"
    --device "$DEVICE"
    --seed 20260629
    --batch-size 1
    --eval-batch-size 1
    --init-mode pretrained
    --mtlalpha 1.0
    --decode-mode beam
    --beam-size "$beam_size"
    --ctc-weight "$CTC_WEIGHT"
    --length-bonus "$LENGTH_BONUS"
    --max-frames 520
    --frame-size 88
    --video-reader opencv
    --eval-progress-every "$EVAL_PROGRESS_EVERY"
    --eval-only
  )
  if [[ "$MAX_EVAL_SAMPLES" != "0" ]]; then
    args+=(--max-test-samples "$MAX_EVAL_SAMPLES")
  fi
  if [[ -n "$lm_path" ]]; then
    args+=(--lm-path "$lm_path" --lm-weight "$lm_weight")
  fi
  uv run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py "${args[@]}" \
    2>&1 | tee "$C71C_ROOT/logs/$name.log"
}

ctc_tag="$CTC_WEIGHT"
lb_tag="$LENGTH_BONUS"

for beam_size in $BEAM_SIZES; do
  run_eval "valid_beam_no_lm_b${beam_size}_ctc${ctc_tag}_lb${lb_tag}" "$VALID_CSV" "$beam_size" "" "0.0"
done

for order in $LM_ORDERS; do
  lm_path="$C71C_ROOT/lm/pinyin_${order}gram.json"
  for beam_size in $BEAM_SIZES; do
    for weight in $LM_WEIGHTS; do
      weight_tag="$weight"
      run_eval "valid_beam_lm_b${beam_size}_ctc${ctc_tag}_lb${lb_tag}_${order}g_w${weight_tag}" \
        "$VALID_CSV" "$beam_size" "$lm_path" "$weight"
    done
  done
done

set +e
uv run python code/pinyin-vsr/scripts/summarize_c71c_lm_decode.py \
  --root "$C71C_ROOT" \
  --greedy-metrics "$GREEDY_METRICS" \
  --output-json "$C71C_ROOT/c71c_lm_decode_summary.json" \
  --output-md "$C71C_ROOT/c71c_lm_decode_summary.md" \
  --selected-env "$C71C_ROOT/selected_config.env" \
  --min-shuffled-per "$MIN_SHUFFLED_PER"
summary_status=$?
set -e

if [[ ! -f "$C71C_ROOT/selected_config.env" ]]; then
  exit "$summary_status"
fi

# shellcheck disable=SC1090
source "$C71C_ROOT/selected_config.env"
run_eval "shuffled_selected_${SELECTED_NAME}" "$SHUFFLED_VALID_CSV" "$SELECTED_BEAM_SIZE" "$SELECTED_LM_PATH" "$SELECTED_LM_WEIGHT"

uv run python code/pinyin-vsr/scripts/summarize_c71c_lm_decode.py \
  --root "$C71C_ROOT" \
  --greedy-metrics "$GREEDY_METRICS" \
  --output-json "$C71C_ROOT/c71c_lm_decode_summary.json" \
  --output-md "$C71C_ROOT/c71c_lm_decode_summary.md" \
  --selected-env "$C71C_ROOT/selected_config.env" \
  --min-shuffled-per "$MIN_SHUFFLED_PER"
