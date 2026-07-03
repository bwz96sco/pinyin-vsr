#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

RUN_ID="${RUN_ID:-C75E_viseme_recoverability}"
OUT="${1:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C75_cnvsrc_road_improvement/${RUN_ID}}"
ROOT="${ROOT:-$PWD}"
UV="${UV:-uv}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026}"
C75_ROOT="${C75_ROOT:-$CAMPAIGN_ROOT/C75_cnvsrc_road_improvement}"
C71E_ROOT="${C71E_ROOT:-$CAMPAIGN_ROOT/C71E_lower_lr_recipe_retry}"
VALID_PRED="${VALID_PRED:-$C71E_ROOT/c71d_full_recipe_train/pinyin_predictions.csv}"
OFFICIAL_PRED="${OFFICIAL_PRED:-$C71E_ROOT/official_test/c71_selected_official_test_greedy/pinyin_predictions.csv}"
BOOTSTRAP_ITERATIONS="${BOOTSTRAP_ITERATIONS:-300}"
SEED="${SEED:-20260703}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\nvalid_pred=%s\nofficial_pred=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$VALID_PRED" "$OFFICIAL_PRED"

for path in "$VALID_PRED" "$OFFICIAL_PRED" code/pinyin-vsr/scripts/analyze_c75e_viseme_recoverability.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

"$UV" run python code/pinyin-vsr/scripts/analyze_c75e_viseme_recoverability.py \
  --prediction "c71e_valid=$VALID_PRED" \
  --prediction "c71e_official=$OFFICIAL_PRED" \
  --primary-name c71e_valid \
  --output-dir "$OUT" \
  --bootstrap-iterations "$BOOTSTRAP_ITERATIONS" \
  --seed "$SEED"

date -Iseconds > "$OUT/finished_at.txt"
