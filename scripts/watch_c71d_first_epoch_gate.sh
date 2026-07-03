#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
C71D_ROOT="${C71D_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71D_full_recipe_existing_architecture}"
TRAIN_DIR="${TRAIN_DIR:-$C71D_ROOT/c71d_full_recipe_train}"
POLL_SECONDS="${POLL_SECONDS:-600}"
MAX_POLLS="${MAX_POLLS:-288}"
UV="${UV:-$HOME/.local/bin/uv}"
LOG="${LOG:-$C71D_ROOT/first_epoch_gate_watch.log}"

cd "$ROOT"
mkdir -p "$C71D_ROOT"
exec > >(tee -a "$LOG") 2>&1

echo "gate_watch_started $(date -Iseconds)"
for ((poll=0; poll<=MAX_POLLS; poll++)); do
  echo "gate_poll=$poll time=$(date -Iseconds)"
  set +e
  "$UV" run python code/pinyin-vsr/scripts/gate_c71d_first_epoch.py \
    --root "$C71D_ROOT" \
    --train-dir "$TRAIN_DIR"
  status=$?
  set -e
  if [[ "$status" == "2" ]]; then
    echo "gate_requested_restart_lower_lr time=$(date -Iseconds)"
    date -Iseconds > "$C71D_ROOT/restart_lower_lr_requested_at.txt"
    exit 2
  fi
  if [[ "$status" == "3" ]]; then
    echo "gate_detected_failure time=$(date -Iseconds)"
    exit 3
  fi
  if [[ -f "$TRAIN_DIR/metrics.json" ]]; then
    echo "final_metrics_present time=$(date -Iseconds)"
    exit 0
  fi
  if [[ -f "$C71D_ROOT/exit_code.txt" ]]; then
    echo "exit_code_present time=$(date -Iseconds)"
    exit 0
  fi
  sleep "$POLL_SECONDS"
done

echo "gate_watch_timeout time=$(date -Iseconds)"
exit 4
