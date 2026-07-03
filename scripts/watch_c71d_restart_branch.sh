#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
C71D_OUT="${C71D_OUT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71D_full_recipe_existing_architecture}"
C71E_OUT="${C71E_OUT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71E_lower_lr_recipe_retry}"
TRAIN_SESSION="${TRAIN_SESSION:-pinyin_c71d_full_recipe}"
C71E_SESSION="${C71E_SESSION:-pinyin_c71e_lower_lr}"
POLL_SECONDS="${POLL_SECONDS:-600}"
MAX_POLLS="${MAX_POLLS:-288}"
UV="${UV:-$HOME/.local/bin/uv}"
LOG="${LOG:-$C71D_OUT/restart_branch_watch.log}"
STATUS_JSON="${STATUS_JSON:-$C71D_OUT/restart_branch_watch_status.json}"

cd "$ROOT"
mkdir -p "$C71D_OUT" "$C71E_OUT"
exec > >(tee -a "$LOG") 2>&1

TRAIN_DIR="$C71D_OUT/c71d_full_recipe_train"

now() {
  date '+%Y-%m-%dT%H:%M:%S%z'
}

write_status() {
  local status="$1"
  local detail="$2"
  "$UV" run python - "$STATUS_JSON" "$status" "$detail" <<'PY'
import json
import sys
from datetime import datetime, timezone

path, status, detail = sys.argv[1:4]
payload = {
    "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    "status": status,
    "detail": detail,
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
PY
}

session_active() {
  tmux has-session -t "$1" 2>/dev/null
}

stop_training_session() {
  if ! session_active "$TRAIN_SESSION"; then
    echo "$(now) train_session_already_absent"
    return 0
  fi
  echo "$(now) send_interrupt session=$TRAIN_SESSION"
  tmux send-keys -t "$TRAIN_SESSION" C-c
  for _ in {1..12}; do
    if ! session_active "$TRAIN_SESSION"; then
      echo "$(now) train_session_stopped_after_interrupt"
      return 0
    fi
    sleep 5
  done
  echo "$(now) kill_session session=$TRAIN_SESSION"
  tmux kill-session -t "$TRAIN_SESSION"
}

launch_c71e() {
  if session_active "$C71E_SESSION"; then
    write_status "c71e_already_active" "C71E tmux session already active"
    return 0
  fi
  if [[ -f "$C71E_OUT/finished_at.txt" || -f "$C71E_OUT/c71d_full_recipe_train/metrics.json" ]]; then
    write_status "c71e_already_has_artifacts" "C71E output already exists"
    return 0
  fi
  echo "$(now) launch_c71e session=$C71E_SESSION out=$C71E_OUT"
  write_status "launching_c71e" "C71D restart gate requested lower-LR retry; launching C71E"
  env -u TMUX tmux new-session -d -s "$C71E_SESSION" \
    "cd '$ROOT' && export PATH=\"\$HOME/.local/bin:\$PATH\" && code/pinyin-vsr/scripts/run_c71e_lower_lr_retry.sh '$C71E_OUT'; echo \$? > '$C71E_OUT/exit_code.txt'"
  write_status "launched_c71e" "C71E lower-LR retry launched after C71D restart gate"
}

echo "$(now) watch_start c71d_out=$C71D_OUT c71e_out=$C71E_OUT poll_seconds=$POLL_SECONDS"
write_status "watching" "checking C71D epoch gates for restart_lower_lr action"

for ((poll=0; poll<=MAX_POLLS; poll++)); do
  echo "$(now) poll=$poll"

  if [[ -f "$TRAIN_DIR/metrics.json" ]]; then
    echo "$(now) final_metrics_present"
    write_status "done" "C71D final metrics exist; restart branch not needed"
    exit 0
  fi

  if ! session_active "$TRAIN_SESSION"; then
    echo "$(now) train_session_missing"
    write_status "train_missing" "C71D train session missing before final metrics; wait for postprocess/failure inspection"
    exit 0
  fi

  set +e
  "$UV" run python code/pinyin-vsr/scripts/gate_c71d_first_epoch.py \
    --root "$C71D_OUT" \
    --train-dir "$TRAIN_DIR"
  status=$?
  set -e

  if [[ "$status" == "2" ]]; then
    echo "$(now) restart_lower_lr_requested"
    date -Iseconds > "$C71D_OUT/restart_lower_lr_requested_at.txt"
    write_status "restart_requested" "Gate requested restart_lower_lr; stopping C71D and launching C71E"
    stop_training_session
    date -Iseconds > "$C71D_OUT/stopped_for_c71e_at.txt"
    launch_c71e
    exit 0
  fi

  if [[ "$status" == "3" ]]; then
    echo "$(now) gate_detected_failure"
    write_status "failure_detected" "C71D gate detected nonzero exit/failure; no automatic retry"
    exit 3
  fi

  write_status "watching" "latest gate status permits continuing C71D"
  sleep "$POLL_SECONDS"
done

echo "$(now) watch_timeout"
write_status "timeout" "restart branch watcher timed out"
exit 4
