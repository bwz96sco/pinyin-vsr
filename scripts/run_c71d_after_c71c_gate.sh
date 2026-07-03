#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026}"
C71C_ROOT="${C71C_ROOT:-$CAMPAIGN_ROOT/C71C_kenlm_decode_c69b}"
C71D_ROOT="${C71D_ROOT:-$CAMPAIGN_ROOT/C71D_full_recipe_existing_architecture}"
C71C_EXIT="${C71C_EXIT:-$C71C_ROOT/exit_code.txt}"
C71C_GATE="${C71C_GATE:-$C71C_ROOT/gate_summary.json}"
C71C_SELECTED_ENV="${C71C_SELECTED_ENV:-$C71C_ROOT/selected_config.env}"
POLL_SECONDS="${POLL_SECONDS:-300}"
MAX_POLLS="${MAX_POLLS:-288}"
C71D_SESSION_NAME="${C71D_SESSION_NAME:-pinyin_c71d_full_recipe}"
WATCH_LOG="${WATCH_LOG:-$C71D_ROOT/watch_c71c_then_c71d.log}"

cd "$ROOT"
mkdir -p "$C71D_ROOT"
exec > >(tee -a "$WATCH_LOG") 2>&1

echo "watch_started $(date -Iseconds)"
echo "c71c_root=$C71C_ROOT"
echo "c71d_root=$C71D_ROOT"

for ((poll=0; poll<=MAX_POLLS; poll++)); do
  if [[ -f "$C71C_EXIT" ]]; then
    exit_code="$(tr -d '[:space:]' < "$C71C_EXIT")"
    echo "c71c_exit_code=$exit_code poll=$poll time=$(date -Iseconds)"
    if [[ "$exit_code" != "0" ]]; then
      echo "c71c_failed_no_c71d_launch"
      exit "$exit_code"
    fi
    break
  fi
  echo "waiting_for_c71c poll=$poll time=$(date -Iseconds)"
  sleep "$POLL_SECONDS"
done

if [[ ! -f "$C71C_EXIT" ]]; then
  echo "timeout_waiting_for_c71c"
  exit 3
fi

if [[ ! -f "$C71C_GATE" ]]; then
  echo "missing_c71c_gate=$C71C_GATE"
  exit 4
fi
if [[ ! -f "$C71C_SELECTED_ENV" ]]; then
  echo "missing_c71c_selected_env=$C71C_SELECTED_ENV"
  exit 5
fi

allow_c71d="$("$HOME/.local/bin/uv" run python - "$C71C_GATE" <<'PY'
import json
import sys
from pathlib import Path

gate = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("1" if gate.get("allow_c71d") is True else "0")
PY
)"
echo "c71c_allow_c71d=$allow_c71d"
if [[ "$allow_c71d" != "1" ]]; then
  echo "c71c_gate_blocks_c71d"
  exit 6
fi

if tmux has-session -t "$C71D_SESSION_NAME" 2>/dev/null; then
  echo "c71d_session_already_exists=$C71D_SESSION_NAME"
  exit 0
fi

echo "launching_c71d $(date -Iseconds)"
env -u TMUX tmux new-session -d -s "$C71D_SESSION_NAME" \
  "cd '$ROOT' && export PATH=\"\$HOME/.local/bin:\$PATH\" && REQUIRE_C71C_PASS=1 code/pinyin-vsr/scripts/run_c71d_full_recipe.sh '$C71D_ROOT'; echo \$? > '$C71D_ROOT/exit_code.txt'"
echo "launched_session=$C71D_SESSION_NAME"
