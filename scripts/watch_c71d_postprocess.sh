#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
OUT="${1:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71D_full_recipe_existing_architecture}"
TRAIN_SESSION="${TRAIN_SESSION:-pinyin_c71d_full_recipe}"
POLL_SECONDS="${POLL_SECONDS:-600}"
LOG="${LOG:-$OUT/postprocess_watch.log}"
STATUS_JSON="${STATUS_JSON:-$OUT/postprocess_watch_status.json}"

cd "$ROOT"
mkdir -p "$OUT"

log() {
  printf "%s %s\n" "$(date -Iseconds)" "$*" | tee -a "$LOG"
}

write_status() {
  local status="$1"
  local detail="$2"
  python - "$STATUS_JSON" "$status" "$detail" <<'PY'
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

log "watch_start out=$OUT train_session=$TRAIN_SESSION poll_seconds=$POLL_SECONDS"
write_status "watching" "waiting for C71D train session to finish"

while true; do
  if [[ -f "$OUT/finished_at.txt" ]]; then
    log "finished_at_exists"
    break
  fi
  if ! tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
    log "train_session_missing"
    break
  fi
  log "train_session_active"
  sleep "$POLL_SECONDS"
done

if [[ ! -f "$OUT/c71d_full_recipe_train/metrics.json" ]]; then
  detail="training metrics missing after train session finished"
  log "$detail"
  write_status "no_metrics" "$detail"
  exit 0
fi

log "postprocess_start force_post_eval"
set +e
FORCE_POST_EVAL=1 REQUIRE_C71C_PASS=1 code/pinyin-vsr/scripts/run_c71d_full_recipe.sh "$OUT"
code=$?
set -e
printf "%s\n" "$code" > "$OUT/postprocess_exit_code.txt"

if [[ "$code" == "0" ]]; then
  log "postprocess_done"
  write_status "done" "corrected post-eval and summary finished"
else
  log "postprocess_failed exit_code=$code"
  write_status "failed" "corrected post-eval failed with exit code $code"
fi

exit "$code"
