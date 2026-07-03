#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026}"
C68C_ROOT="${C68C_ROOT:-$CAMPAIGN_ROOT/C68C_ctc_first_8k_to_full_scaling_run}"
C69B_ROOT="${C69B_ROOT:-$CAMPAIGN_ROOT/C69B_bn_freeze_layerwise}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_ROOT/official_scale_splits_seed20260626/data}"
UNITS_PATH="${UNITS_PATH:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer/pinyin_units.txt}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
TEST_CSV="${TEST_CSV:-$SPLIT_ROOT/test3908.csv}"
C69B_RUN_DIR="${C69B_RUN_DIR:-$C69B_ROOT/c69b_bn_freeze_layerwise_from_base}"
C69B_PREDICTIONS_CSV="${C69B_PREDICTIONS_CSV:-$C69B_RUN_DIR/pinyin_predictions.csv}"
C69B_METRICS_JSON="${C69B_METRICS_JSON:-$C69B_RUN_DIR/metrics.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$CAMPAIGN_ROOT/C71A_label_metric_split_audit}"
EXPECTED_C69B_VALID_PER="${EXPECTED_C69B_VALID_PER:-0.6418770825151081}"
FAIL_ON_TRANSCRIPT_OVERLAP="${FAIL_ON_TRANSCRIPT_OVERLAP:-0}"

args=(
  --units-path "$UNITS_PATH"
  --refs-csv "$REFS_CSV"
  --train-csv "$TRAIN_CSV"
  --valid-csv "$VALID_CSV"
  --test-csv "$TEST_CSV"
  --c69b-predictions-csv "$C69B_PREDICTIONS_CSV"
  --c69b-metrics-json "$C69B_METRICS_JSON"
  --expected-c69b-valid-per "$EXPECTED_C69B_VALID_PER"
  --output-dir "$OUTPUT_DIR"
)

if [[ "$FAIL_ON_TRANSCRIPT_OVERLAP" == "1" ]]; then
  args+=(--fail-on-transcript-overlap)
fi

uv run python code/pinyin-vsr/scripts/audit_c71a_label_metric_split.py "${args[@]}"
