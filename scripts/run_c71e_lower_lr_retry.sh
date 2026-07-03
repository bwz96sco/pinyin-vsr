#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
RUN_ID="${RUN_ID:-C71E_lower_lr_recipe_retry}"
OUT="${1:-runs/experiments/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"

# C71E = same architecture/recipe as C71D, with 5x lower LR after C71D health gate requests retry.
export RUN_ID
export ROOT
export LR="${LR:-0.0001}"
export FRONTEND_LR="${FRONTEND_LR:-0.00001}"
export ENCODER_BOTTOM_LR="${ENCODER_BOTTOM_LR:-0.00002}"
export ENCODER_MIDDLE_LR="${ENCODER_MIDDLE_LR:-0.00005}"
export ENCODER_TOP_LR="${ENCODER_TOP_LR:-0.0001}"
export HEAD_LR="${HEAD_LR:-0.0002}"
export EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-5}"

cd "$ROOT"
exec code/pinyin-vsr/scripts/run_c71d_full_recipe.sh "$OUT"
