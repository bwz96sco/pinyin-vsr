#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

RUN_ID="${RUN_ID:-C75D_checkpoint_averaging}"
OUT="${1:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C75_cnvsrc_road_improvement/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026}"
SPLIT_ROOT="${SPLIT_ROOT:-$CAMPAIGN_ROOT/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
C71E_TRAIN_DIR="${C71E_TRAIN_DIR:-$CAMPAIGN_ROOT/C71E_lower_lr_recipe_retry/c71d_full_recipe_train}"
C75C_TRAIN_DIR="${C75C_TRAIN_DIR:-$CAMPAIGN_ROOT/C75_cnvsrc_road_improvement/C75C_cnvsrc_continue_from_c71e_best_low_lr/c75c_train}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-20260703}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
C71E_BASELINE_PER="${C71E_BASELINE_PER:-0.6161457475516591}"

cd "$ROOT"
mkdir -p "$OUT"/{averaged,evals,logs}
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\n" "$RUN_ID" "$ROOT" "$OUT"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$REFS_CSV" \
  "$C71E_TRAIN_DIR/eval_checkpoint_index.json" \
  code/pinyin-vsr/scripts/average_cnvsrc_checkpoints.py \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

run_average() {
  local label="$1"
  local run_dir="$2"
  local top_k="$3"
  shift 3
  local ckpt="$OUT/averaged/${label}.pt"
  local audit="$OUT/averaged/${label}_audit.json"
  "$UV" run python code/pinyin-vsr/scripts/average_cnvsrc_checkpoints.py \
    --run-dir "$run_dir" \
    --top-k "$top_k" \
    "$@" \
    --output-checkpoint "$ckpt" \
    --output-audit "$audit"
}

run_eval() {
  local label="$1"
  local ckpt="$OUT/averaged/${label}.pt"
  local eval_dir="$OUT/evals/${label}_valid_greedy"
  if [[ ! -f "$ckpt" ]]; then
    printf "skip_eval_missing_checkpoint %s\n" "$ckpt"
    return 0
  fi
  if [[ -f "$eval_dir/metrics.json" ]]; then
    printf "skip_existing_eval %s\n" "$eval_dir/metrics.json"
    return 0
  fi
  mkdir -p "$eval_dir"
  PYTHONUNBUFFERED=1 "$UV" run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$ckpt" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$VALID_CSV" \
    --refs-csv "$REFS_CSV" \
    --output-dir "$eval_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size 1 \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --epochs 0 \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --decode-mode ctc_greedy \
    --beam-size 5 \
    --ctc-weight 0.3 \
    --length-bonus 0.0 \
    --mtlalpha 0.3 \
    --eval-progress-every 250 \
    --eval-only
}

run_average c71e_top3 "$C71E_TRAIN_DIR" 3
run_average c71e_top5 "$C71E_TRAIN_DIR" 5
run_average c71e_epoch2_3_4_window "$C71E_TRAIN_DIR" 3 --epoch 2 --epoch 3 --epoch 4

for label in c71e_top3 c71e_top5 c71e_epoch2_3_4_window; do
  run_eval "$label"
done

if [[ -f "$C75C_TRAIN_DIR/eval_checkpoint_index.json" ]]; then
  C75C_COUNT="$("$UV" run python - "$C75C_TRAIN_DIR/eval_checkpoint_index.json" <<'PY'
import json
import sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(len(rows))
PY
)"
  if [[ "$C75C_COUNT" -ge 3 ]]; then
    run_average c75c_top3 "$C75C_TRAIN_DIR" 3
    run_eval c75c_top3
  fi
  if [[ "$C75C_COUNT" -ge 5 ]]; then
    run_average c75c_top5 "$C75C_TRAIN_DIR" 5
    run_eval c75c_top5
  fi
else
  printf "skip_c75c_no_eval_index %s\n" "$C75C_TRAIN_DIR/eval_checkpoint_index.json"
fi

"$UV" run python - "$OUT" "$C71E_BASELINE_PER" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
baseline = float(sys.argv[2])
rows = []
for metrics_path in sorted((out / "evals").glob("*/metrics.json")):
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows.append({
        "label": metrics_path.parent.name.replace("_valid_greedy", ""),
        "metrics_path": str(metrics_path),
        "per": float(metrics["per"]),
        "substitutions": metrics.get("total_substitutions"),
        "deletions": metrics.get("total_deletions"),
        "insertions": metrics.get("total_insertions"),
        "mean_hyp_ref_length_ratio": metrics.get("mean_hyp_ref_length_ratio"),
        "checkpoint_path": metrics.get("checkpoint_load", {}).get("checkpoint_path", ""),
    })
rows.sort(key=lambda row: row["per"])
best = rows[0] if rows else None
best_per = best["per"] if best else None
improvement = baseline - best_per if best else None
if best is None:
    verdict = "incomplete"
    decision = "No C75D eval metrics produced."
elif best_per <= 0.606:
    verdict = "official_unlock_candidate"
    decision = "Best averaged checkpoint reaches valid <= 0.606; run confirmation valid decode before official test."
elif best_per <= 0.610:
    verdict = "near_unlock_robustness_required"
    decision = "Best averaged checkpoint reaches <= 0.610 but not <= 0.606; keep official locked and run robustness checks."
elif best_per < baseline:
    verdict = "small_valid_improvement"
    decision = "Averaging improves over C71E but misses the <= 0.610 campaign gate."
else:
    verdict = "no_valid_improvement"
    decision = "Checkpoint averaging did not improve over C71E."
gate = {
    "campaign_id": "C75D",
    "verdict": verdict,
    "baseline_valid_per": baseline,
    "best_valid_per": best_per,
    "improvement": improvement,
    "best": best,
    "rows": rows,
    "official_test_locked": not (best_per is not None and best_per <= 0.606),
    "decision": decision,
}
(out / "gate_summary.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
(out / "metrics.json").write_text(json.dumps({"rows": rows, "gate": gate}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(gate, indent=2, ensure_ascii=False))
PY

date -Iseconds > "$OUT/finished_at.txt"
