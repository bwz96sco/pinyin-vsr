#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026}"
C69B_ROOT="${C69B_ROOT:-$CAMPAIGN_ROOT/C69B_bn_freeze_layerwise}"
C71A_GATE_JSON="${C71A_GATE_JSON:-$CAMPAIGN_ROOT/C71A_label_metric_split_audit/c71a_gate_summary.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$CAMPAIGN_ROOT/C71B_c69b_sdi_diagnostic}"

predictions=(
  --prediction "valid_greedy=$C69B_ROOT/c69b_bn_freeze_layerwise_from_base/pinyin_predictions.csv"
  --prediction "official_test_greedy=$C69B_ROOT/c69b_official_test_greedy/pinyin_predictions.csv"
  --prediction "valid_shuffled_greedy=$C69B_ROOT/c69b_valid_shuffled_video_greedy/pinyin_predictions.csv"
)

if [[ -f "$C69B_ROOT/c69b_best_calibrated_valid/pinyin_predictions.csv" ]]; then
  predictions+=(--prediction "valid_calibrated=$C69B_ROOT/c69b_best_calibrated_valid/pinyin_predictions.csv")
fi

if [[ -f "$C69B_ROOT/c69b_official_test_calibrated_c69e_fixed/pinyin_predictions.csv" ]]; then
  predictions+=(--prediction "official_test_calibrated=$C69B_ROOT/c69b_official_test_calibrated_c69e_fixed/pinyin_predictions.csv")
fi

uv run python code/pinyin-vsr/scripts/diagnose_c71b_c69b_sdi.py \
  --c71a-gate-json "$C71A_GATE_JSON" \
  --require-c71a-pass \
  --output-dir "$OUTPUT_DIR" \
  "${predictions[@]}"
