#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

RUN_ID="${RUN_ID:-C71_selected_official_test}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026}"
SELECTED_ROOT="${SELECTED_ROOT:-$CAMPAIGN_ROOT/C71E_lower_lr_recipe_retry}"
TRAIN_DIR="${TRAIN_DIR:-$SELECTED_ROOT/c71d_full_recipe_train}"
OUT="${1:-$SELECTED_ROOT/official_test}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
C68C_ROOT="${C68C_ROOT:-$CAMPAIGN_ROOT/C68C_ctc_first_8k_to_full_scaling_run}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_ROOT/official_scale_splits_seed20260626/data}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
TEST_CSV="${TEST_CSV:-$SPLIT_ROOT/test3908.csv}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"
GATE_SUMMARY="${GATE_SUMMARY:-$SELECTED_ROOT/gate_summary.json}"
RECIPE_SUMMARY="${RECIPE_SUMMARY:-$SELECTED_ROOT/c71d_full_recipe_summary.json}"
FINISHED_AT="${FINISHED_AT:-$SELECTED_ROOT/finished_at.txt}"
SEED="${SEED:-20260629}"
DEVICE="${DEVICE:-cuda}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
MTLALPHA="${MTLALPHA:-0.3}"
EVAL_PROGRESS_EVERY="${EVAL_PROGRESS_EVERY:-250}"
FORCE="${FORCE:-0}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/official_test_runner.log") 2>&1

date -Iseconds > "$OUT/official_test_started_at.txt"
printf "run_id=%s\nroot=%s\nselected_root=%s\nout=%s\n" "$RUN_ID" "$ROOT" "$SELECTED_ROOT" "$OUT"

if [[ -f "$OUT/official_test_summary.json" && "$FORCE" != "1" ]]; then
  echo "skip_existing_official_test_summary $OUT/official_test_summary.json"
  exit 0
fi

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS_CSV" \
  "$GATE_SUMMARY" "$RECIPE_SUMMARY" "$FINISHED_AT" "$TRAIN_DIR/metrics.json" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

UV_RUN=("$UV" run python)
SELECTION_JSON="$OUT/official_test_selection.json"
BEST_CHECKPOINT="$("${UV_RUN[@]}" - "$GATE_SUMMARY" "$RECIPE_SUMMARY" "$TRAIN_DIR/metrics.json" "$SELECTION_JSON" <<'PY'
import json
import sys
from pathlib import Path

gate_path, summary_path, train_metrics_path, out_path = map(Path, sys.argv[1:5])
gate = json.loads(gate_path.read_text(encoding="utf-8"))
summary = json.loads(summary_path.read_text(encoding="utf-8"))
train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))
verdict = gate.get("verdict")
allowed = {"analysis_paper_route", "cautious_paper_route"}
if verdict not in allowed:
    raise SystemExit(f"C71 selected gate does not unlock official test: verdict={verdict}")
primary_per = summary.get("primary_gate_per")
if primary_per is None or float(primary_per) > 0.65:
    raise SystemExit(f"C71 primary valid PER does not unlock official test: {primary_per}")
checkpoint = summary.get("best_checkpoint_path") or train_metrics.get("best_checkpoint_path")
if not checkpoint:
    checkpoint = str(train_metrics_path.parent / "best_valid_checkpoint.pt")
checkpoint_path = Path(checkpoint)
if not checkpoint_path.exists():
    raise SystemExit(f"C71 selected checkpoint missing: {checkpoint}")
selection = {
    "selection_policy": "Official test unlocked only after final C71 valid-selected gate is analysis_paper_route or cautious_paper_route; no test-set tuning.",
    "gate_summary": str(gate_path),
    "recipe_summary": str(summary_path),
    "gate_verdict": verdict,
    "primary_gate_view": summary.get("primary_gate_view"),
    "primary_valid_per": primary_per,
    "best_checkpoint_path": str(checkpoint_path),
    "best_valid_epoch": train_metrics.get("best_valid_epoch"),
    "best_valid_per_during_training": train_metrics.get("best_valid_per"),
}
out_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(checkpoint_path)
PY
)"

run_eval() {
  local name="$1"
  local run_dir="$OUT/$name"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$BEST_CHECKPOINT" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$TEST_CSV" \
    --refs-csv "$REFS_CSV" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --mtlalpha "$MTLALPHA" \
    --eval-only \
    --decode-mode ctc_greedy \
    --eval-progress-every "$EVAL_PROGRESS_EVERY"
}

run_eval "c71_selected_official_test_greedy"

"${UV_RUN[@]}" - "$OUT" "$SELECTION_JSON" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
selection = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
metrics_path = out / "c71_selected_official_test_greedy" / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
summary = {
    "run_id": "C71_selected_official_test",
    "status": "completed_official_test" if metrics.get("per") is not None else "missing_official_test_metrics",
    "selection": selection,
    "official_test_greedy": {
        "metrics_path": str(metrics_path),
        "per": metrics.get("per"),
        "total_substitutions": metrics.get("total_substitutions"),
        "total_deletions": metrics.get("total_deletions"),
        "total_insertions": metrics.get("total_insertions"),
        "total_ref_tokens": metrics.get("total_ref_tokens"),
        "total_hyp_tokens": metrics.get("total_hyp_tokens"),
        "mean_hyp_ref_length_ratio": metrics.get("mean_hyp_ref_length_ratio"),
        "short_hypothesis_rate": metrics.get("short_hypothesis_rate"),
        "invalid_pinyin_token_rate": metrics.get("invalid_pinyin_token_rate"),
        "decode_mode": metrics.get("decode_mode"),
    },
}
(out / "official_test_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/official_test_finished_at.txt"
