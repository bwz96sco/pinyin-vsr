#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
OUT="${OUT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C71E_lower_lr_recipe_retry}"
TRAIN_SESSION="${TRAIN_SESSION:-pinyin_c71e_lower_lr}"
POLL_SECONDS="${POLL_SECONDS:-600}"
MAX_POLLS="${MAX_POLLS:-288}"
UV="${UV:-$HOME/.local/bin/uv}"
LOG="${LOG:-$OUT/health_watch.log}"
STATUS_JSON="${STATUS_JSON:-$OUT/health_watch_status.json}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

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

write_snapshot_status() {
  local status="$1"
  local detail="$2"
  "$UV" run python - "$STATUS_JSON" "$status" "$detail" "$OUT" "$TRAIN_DIR" "$TRAIN_SESSION" <<'PY'
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
status = sys.argv[2]
detail = sys.argv[3]
out = Path(sys.argv[4])
train_dir = Path(sys.argv[5])
train_session = sys.argv[6]

def run(cmd: list[str]) -> list[str]:
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
    except Exception as exc:
        return [repr(exc)]
    text = proc.stdout.strip() or proc.stderr.strip()
    return text.splitlines() if text else []

sessions = run(["tmux", "list-sessions"])
c71_sessions = [line.split(":", 1)[0] for line in sessions if line.startswith("pinyin_c71")]
gpu = run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"])
apps = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
log_path = train_dir / "training_log.csv"
rows = []
evals = []
if log_path.exists():
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        evals = [row for row in rows if row.get("valid_per")]
debug_dir = train_dir / "augment_debug_frames"
debug_files = sorted(debug_dir.glob("*")) if debug_dir.exists() else []
payload = {
    "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    "status": status,
    "detail": detail,
    "out": str(out),
    "train_session": train_session,
    "sessions": c71_sessions,
    "gpu": gpu,
    "apps": apps,
    "training_log_exists": log_path.exists(),
    "training_log_rows": len(rows),
    "eval_rows": len(evals),
    "latest_eval": {k: evals[-1].get(k) for k in ("epoch", "batch_idx", "valid_per", "loss", "loss_ctc", "loss_att", "decoder_acc", "lr")} if evals else None,
    "debug_frame_count": len(debug_files),
    "latest_debug_frames": [str(item) for item in debug_files[-5:]],
    "metrics_exists": (train_dir / "metrics.json").exists(),
    "gate_summary_exists": (out / "gate_summary.json").exists(),
    "finished_at_exists": (out / "finished_at.txt").exists(),
    "exit_code_exists": (out / "exit_code.txt").exists(),
}
with path.open("w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
PY
}

session_active() {
  tmux has-session -t "$1" 2>/dev/null
}

echo "$(now) health_watch_start out=$OUT session=$TRAIN_SESSION poll_seconds=$POLL_SECONDS"
TRAIN_DIR="$OUT/c71d_full_recipe_train"
write_snapshot_status "watching" "C71E health watcher active"

for ((poll=0; poll<=MAX_POLLS; poll++)); do
  echo "$(now) poll=$poll"
  echo "$(now) sessions"
  tmux list-sessions 2>/dev/null | grep 'pinyin_c71' || true
  echo "$(now) gpu"
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true
  echo "$(now) apps"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true

  if [[ -f "$TRAIN_DIR/training_log.csv" ]]; then
    echo "$(now) training_log"
    "$UV" run python - "$TRAIN_DIR/training_log.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
rows = list(csv.DictReader(path.open()))
evals = [row for row in rows if row.get("valid_per")]
payload = {
    "rows": len(rows),
    "eval_rows": len(evals),
    "last": {k: rows[-1].get(k) for k in ("epoch", "batch_idx", "loss", "loss_ctc", "loss_att", "decoder_acc", "valid_per", "lr")} if rows else None,
    "last_eval": {k: evals[-1].get(k) for k in ("epoch", "batch_idx", "valid_per", "checkpoint_score", "lr", "loss", "loss_ctc", "loss_att", "decoder_acc")} if evals else None,
}
print(json.dumps(payload, ensure_ascii=False))
PY
  fi

  if [[ -d "$TRAIN_DIR/augment_debug_frames" ]]; then
    echo "$(now) augment_debug_tail"
    find "$TRAIN_DIR/augment_debug_frames" -maxdepth 1 -type f -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | tail -5 || true
  fi

  if [[ -f "$OUT/gate_summary.json" && -f "$OUT/finished_at.txt" ]]; then
    write_snapshot_status "done" "C71E summary gate and finished_at exist"
    exit 0
  fi
  if [[ -f "$TRAIN_DIR/metrics.json" ]]; then
    write_snapshot_status "post_eval_running" "C71E training metrics exist; waiting for summary gate"
    sleep "$POLL_SECONDS"
    continue
  fi
  if [[ -f "$OUT/gate_summary.json" ]]; then
    write_snapshot_status "gate_summary_present" "C71E gate summary exists; waiting for finished_at"
    sleep "$POLL_SECONDS"
    continue
  fi
  if [[ -f "$OUT/exit_code.txt" ]]; then
    write_snapshot_status "exit_code_present" "C71E exit_code.txt exists"
    exit 0
  fi
  if ! session_active "$TRAIN_SESSION"; then
    write_snapshot_status "train_session_missing" "C71E train tmux session missing before final metrics"
    exit 0
  fi

  write_snapshot_status "watching" "C71E train session active"
  sleep "$POLL_SECONDS"
done

write_snapshot_status "timeout" "C71E health watcher reached max polls"
exit 4
