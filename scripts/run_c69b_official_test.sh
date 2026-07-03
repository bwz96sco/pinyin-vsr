#!/usr/bin/env bash
set -euo pipefail

RUN_ID="C69B_official_test"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SEED="${SEED:-20260626}"
C68C_OUT="${C68C_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_OUT/official_scale_splits_seed${SEED}}"
C69B_OUT="${C69B_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C69B_bn_freeze_layerwise}"
OUT="${1:-$C69B_OUT}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
CAL_CTC_TEMPERATURE="${CAL_CTC_TEMPERATURE:-0.8}"
CAL_CTC_BLANK_PENALTY="${CAL_CTC_BLANK_PENALTY:-0.0}"
CAL_CTC_PINYIN_BONUS="${CAL_CTC_PINYIN_BONUS:-0.5}"
CAL_CTC_EOS_PENALTY="${CAL_CTC_EOS_PENALTY:-0.0}"
C68C_BASELINE_TEST_PER="${C68C_BASELINE_TEST_PER:-0.7463264449316602}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/official_test_runner.log") 2>&1

date -Iseconds > "$OUT/official_test_started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\nc69b_out=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$C69B_OUT"

UV_RUN=("$UV" run python)
TRAINFULL="$SPLIT_ROOT/data/train30341.csv"
VALID="$SPLIT_ROOT/data/valid1959.csv"
TEST="$SPLIT_ROOT/data/test3908.csv"
REFS="$SPLIT_ROOT/data/pinyin_refs_c68c.csv"
GATE="$C69B_OUT/gate_summary.json"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$TRAINFULL" "$VALID" "$TEST" "$REFS" "$GATE" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

BEST_CHECKPOINT="$("${UV_RUN[@]}" - "$GATE" <<'PY'
import json
import sys
from pathlib import Path

gate = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
best = gate.get("best") or {}
status = gate.get("status")
valid_per = best.get("valid_per")
checkpoint = best.get("checkpoint_path") or ""
if status != "passed_valid_gate":
    raise SystemExit(f"C69B gate not passed: status={status}")
if valid_per is None or float(valid_per) >= 0.70:
    raise SystemExit(f"C69B valid PER does not unlock official test: {valid_per}")
if not checkpoint or not Path(checkpoint).exists():
    raise SystemExit(f"C69B best checkpoint missing: {checkpoint}")
print(checkpoint)
PY
)"

run_eval() {
  local name="$1"
  local checkpoint="$2"
  local csv_path="$3"
  local refs_path="$4"
  local temperature="${5:-1.0}"
  local blank_penalty="${6:-0.0}"
  local pinyin_bonus="${7:-0.0}"
  local eos_penalty="${8:-0.0}"
  local run_dir="$OUT/$name"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAINFULL" \
    --valid-csv "$VALID" \
    --test-csv "$csv_path" \
    --refs-csv "$refs_path" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --mtlalpha 1.0 \
    --eval-only \
    --decode-mode ctc_greedy \
    --ctc-temperature "$temperature" \
    --ctc-blank-penalty "$blank_penalty" \
    --ctc-pinyin-bonus "$pinyin_bonus" \
    --ctc-eos-penalty "$eos_penalty" \
    --eval-progress-every 250
}

run_eval "c69b_official_test_greedy" "$BEST_CHECKPOINT" "$TEST" "$REFS"
run_eval "c69b_official_test_calibrated_c69e_fixed" "$BEST_CHECKPOINT" "$TEST" "$REFS" \
  "$CAL_CTC_TEMPERATURE" "$CAL_CTC_BLANK_PENALTY" "$CAL_CTC_PINYIN_BONUS" "$CAL_CTC_EOS_PENALTY"

"${UV_RUN[@]}" - "$OUT" "$GATE" "$C68C_BASELINE_TEST_PER" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
gate = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
baseline_test_per = float(sys.argv[3])

def load(rel: str) -> dict:
    path = out / rel / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

greedy = load("c69b_official_test_greedy")
calibrated = load("c69b_official_test_calibrated_c69e_fixed")
best = gate.get("best") or {}
summary = {
    "run_id": "C69B_official_test",
    "status": "completed_official_test" if greedy.get("per") is not None else "missing_official_test_metrics",
    "selection_policy": "Official test unlocked only after C69B primary greedy valid PER < 0.70; no test-set tuning.",
    "selected_checkpoint": best.get("checkpoint_path"),
    "selected_valid_per": best.get("valid_per"),
    "c68c_baseline_test_per": baseline_test_per,
    "official_test_greedy": {
        "per": greedy.get("per"),
        "short_hypothesis_rate": greedy.get("short_hypothesis_rate"),
        "mean_hyp_ref_length_ratio": greedy.get("mean_hyp_ref_length_ratio"),
        "invalid_pinyin_token_rate": greedy.get("invalid_pinyin_token_rate"),
    },
    "official_test_calibrated_c69e_fixed": {
        "per": calibrated.get("per"),
        "temperature": calibrated.get("ctc_temperature"),
        "blank_penalty": calibrated.get("ctc_blank_penalty"),
        "pinyin_bonus": calibrated.get("ctc_pinyin_bonus"),
        "eos_penalty": calibrated.get("ctc_eos_penalty"),
        "short_hypothesis_rate": calibrated.get("short_hypothesis_rate"),
        "mean_hyp_ref_length_ratio": calibrated.get("mean_hyp_ref_length_ratio"),
        "invalid_pinyin_token_rate": calibrated.get("invalid_pinyin_token_rate"),
    },
    "greedy_improves_over_c68c_test": None
    if greedy.get("per") is None
    else float(greedy["per"]) < baseline_test_per,
}
(out / "official_test_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/official_test_finished_at.txt"
