#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
C71D_OUT="${C71D_OUT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71D_full_recipe_existing_architecture}"
C71E_OUT="${C71E_OUT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71E_lower_lr_recipe_retry}"
TRAIN_SESSION="${TRAIN_SESSION:-pinyin_c71d_full_recipe}"
POSTPROCESS_SESSION="${POSTPROCESS_SESSION:-pinyin_c71d_postprocess_watch}"
C71E_SESSION="${C71E_SESSION:-pinyin_c71e_lower_lr}"
POLL_SECONDS="${POLL_SECONDS:-600}"

cd "$ROOT"

mkdir -p "$C71D_OUT"
LOG="$C71D_OUT/final_branch_watch.log"
STATUS_JSON="$C71D_OUT/final_branch_watch_status.json"
GATE_SUMMARY="$C71D_OUT/gate_summary.json"

now() {
  date '+%Y-%m-%dT%H:%M:%S%z'
}

write_status() {
  local status="$1"
  local detail="$2"
  "$HOME/.local/bin/uv" run python - "$STATUS_JSON" "$status" "$detail" <<'PY'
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

read_gate_verdict() {
  "$HOME/.local/bin/uv" run python - "$GATE_SUMMARY" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    print("")
    raise SystemExit(0)
data = json.loads(path.read_text(encoding="utf-8"))
print(data.get("verdict") or "")
PY
}

session_active() {
  tmux has-session -t "$1" 2>/dev/null
}

echo "$(now) watch_start c71d_out=$C71D_OUT c71e_out=$C71E_OUT poll_seconds=$POLL_SECONDS" >> "$LOG"
write_status "watching" "waiting for C71D final gate summary"

while true; do
  if session_active "$TRAIN_SESSION"; then
    echo "$(now) train_session_active" >> "$LOG"
    write_status "watching_training" "waiting for C71D training session to finish"
    sleep "$POLL_SECONDS"
    continue
  fi

  if session_active "$POSTPROCESS_SESSION"; then
    echo "$(now) postprocess_session_active" >> "$LOG"
    write_status "watching_postprocess" "waiting for C71D postprocess watcher to finish"
    sleep "$POLL_SECONDS"
    continue
  fi

  if [[ ! -f "$GATE_SUMMARY" ]]; then
    echo "$(now) missing_gate_summary" >> "$LOG"
    write_status "missing_gate_summary" "C71D training/postprocess ended but gate_summary.json is missing"
    sleep "$POLL_SECONDS"
    continue
  fi

  VERDICT="$(read_gate_verdict)"
  echo "$(now) gate_verdict=$VERDICT" >> "$LOG"

  if [[ "$VERDICT" == "recipe_retry_route" ]]; then
    if session_active "$C71E_SESSION"; then
      write_status "c71e_already_active" "C71E tmux session already active"
      exit 0
    fi
    if [[ -f "$C71E_OUT/finished_at.txt" || -f "$C71E_OUT/c71d_full_recipe_train/metrics.json" ]]; then
      write_status "c71e_already_has_artifacts" "C71E output already exists"
      exit 0
    fi
    echo "$(now) launch_c71e session=$C71E_SESSION out=$C71E_OUT" >> "$LOG"
    write_status "launching_c71e" "C71D final gate requested recipe retry; launching C71E"
    env -u TMUX tmux new-session -d -s "$C71E_SESSION" \
      "cd '$ROOT' && code/pinyin-vsr/scripts/run_c71e_lower_lr_retry.sh '$C71E_OUT'"
    write_status "launched_c71e" "C71E lower-LR retry launched"
    exit 0
  fi

  write_status "no_retry" "C71D final gate verdict is ${VERDICT:-empty}; no C71E launch"
  exit 0
done
