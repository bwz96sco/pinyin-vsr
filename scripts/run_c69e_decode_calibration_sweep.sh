#!/usr/bin/env bash
set -euo pipefail

RUN_ID="C69E_decode_calibration_sweep"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SEED="${SEED:-20260626}"
C68C_OUT="${C68C_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run}"
C69_OUT="${C69_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C69_cnvsrc_schedule_repair}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_OUT/official_scale_splits_seed${SEED}}"
C68C_CHECKPOINT="${C68C_CHECKPOINT:-$C68C_OUT/scale30341_from_scale16k_best/best_valid_checkpoint.pt}"
C69A_CHECKPOINT="${C69A_CHECKPOINT:-$C69_OUT/c69a_low_lr_from_c68c_best/best_valid_checkpoint.pt}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
BLANK_PENALTIES="${BLANK_PENALTIES:-0,0.5,1.0,1.5,2.0,3.0,5.0}"
TEMPERATURES="${TEMPERATURES:-0.8,1.0,1.2}"
PINYIN_BONUSES="${PINYIN_BONUSES:-0,0.3,0.5,1.0}"
EOS_PENALTIES="${EOS_PENALTIES:-0}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\n" "$RUN_ID" "$ROOT" "$OUT"

UV_RUN=("$UV" run python)
VALID="$SPLIT_ROOT/data/valid1959.csv"
REFS="$SPLIT_ROOT/data/pinyin_refs_c68c.csv"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$VALID" "$REFS" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  code/pinyin-vsr/scripts/sweep_ctc_decode_calibration.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

run_sweep() {
  local name="$1"
  local checkpoint="$2"
  local expected_per="$3"
  local run_dir="$OUT/$name"
  if [[ ! -f "$checkpoint" ]]; then
    printf "SKIP missing checkpoint %s %s\n" "$name" "$checkpoint"
    return 0
  fi
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/sweep_ctc_decode_calibration.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint "$name=$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --eval-csv "$VALID" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --mtlalpha 1.0 \
    --blank-penalties "$BLANK_PENALTIES" \
    --temperatures "$TEMPERATURES" \
    --pinyin-bonuses "$PINYIN_BONUSES" \
    --eos-penalties "$EOS_PENALTIES" \
    --expected-identity-per "$expected_per" \
    --reuse-cache
}

run_sweep "c68c" "$C68C_CHECKPOINT" "0.7171960319772966"
run_sweep "c69a" "$C69A_CHECKPOINT" "0.7140667164992208"

"${UV_RUN[@]}" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for path in sorted(out.glob("*/summary.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("global_best"):
        rows.append(payload["global_best"])
best = min(rows, key=lambda row: float(row["per"])) if rows else None
summary = {
    "run_id": "C69E_decode_calibration_sweep",
    "status": "passed_valid_gate" if best and float(best["per"]) < 0.70 else ("completed_no_gate" if best else "empty"),
    "gate_valid_per": 0.70,
    "best": best,
    "rows": rows,
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
