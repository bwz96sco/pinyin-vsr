#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
SELECTED_ROOT="${SELECTED_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71E_lower_lr_recipe_retry}"
TRAIN_SESSION="${TRAIN_SESSION:-pinyin_c71e_lower_lr}"
OFFICIAL_SESSION="${OFFICIAL_SESSION:-pinyin_c71e_official_test}"
OFFICIAL_OUT="${OFFICIAL_OUT:-$SELECTED_ROOT/official_test}"
POLL_SECONDS="${POLL_SECONDS:-600}"
MAX_POLLS="${MAX_POLLS:-432}"
LOG="${LOG:-$SELECTED_ROOT/final_gate_official_watch.log}"
STATUS_JSON="${STATUS_JSON:-$SELECTED_ROOT/final_gate_official_watch_status.json}"

cd "$ROOT"
mkdir -p "$SELECTED_ROOT"
exec >> "$LOG" 2>&1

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
from pathlib import Path

path = Path(sys.argv[1])
payload = {
    "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    "status": sys.argv[2],
    "detail": sys.argv[3],
}
path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY
}

session_active() {
  tmux has-session -t "$1" 2>/dev/null
}

read_verdict() {
  "$UV" run python - "$SELECTED_ROOT/gate_summary.json" <<'PY'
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

echo "$(now) watch_start selected_root=$SELECTED_ROOT train_session=$TRAIN_SESSION official_session=$OFFICIAL_SESSION"
write_status "watching" "waiting for C71E final gate"

for ((poll=0; poll<=MAX_POLLS; poll++)); do
  echo "$(now) poll=$poll"

  if [[ -f "$OFFICIAL_OUT/official_test_summary.json" ]]; then
    write_status "official_done" "official_test_summary.json exists"
    exit 0
  fi

  if session_active "$OFFICIAL_SESSION"; then
    write_status "official_running" "official test session active"
    sleep "$POLL_SECONDS"
    continue
  fi

  if session_active "$TRAIN_SESSION"; then
    write_status "waiting_training" "C71E training session active"
    sleep "$POLL_SECONDS"
    continue
  fi

  if [[ ! -f "$SELECTED_ROOT/finished_at.txt" || ! -f "$SELECTED_ROOT/gate_summary.json" ]]; then
    write_status "waiting_final_gate" "C71E final finished_at/gate_summary missing"
    sleep "$POLL_SECONDS"
    continue
  fi

  verdict="$(read_verdict)"
  echo "$(now) gate_verdict=$verdict"
  case "$verdict" in
    analysis_paper_route|cautious_paper_route)
      write_status "launching_official_test" "C71E final valid gate passed; launching one official test"
      env -u TMUX tmux new-session -d -s "$OFFICIAL_SESSION" \
        "cd '$ROOT' && SELECTED_ROOT='$SELECTED_ROOT' code/pinyin-vsr/scripts/run_c71_selected_official_test.sh '$OFFICIAL_OUT'"
      write_status "official_test_launched" "official test session launched"
      exit 0
      ;;
    "")
      write_status "missing_verdict" "gate_summary exists but verdict is empty"
      sleep "$POLL_SECONDS"
      ;;
    *)
      write_status "official_locked" "C71E verdict $verdict does not unlock official test"
      exit 0
      ;;
  esac
done

write_status "timeout" "watcher reached max polls before official test launch"
exit 4
