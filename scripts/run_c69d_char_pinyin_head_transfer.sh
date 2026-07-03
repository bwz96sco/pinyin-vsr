#!/usr/bin/env bash
set -euo pipefail

RUN_ID="C69D_char_to_pinyin_head_transfer"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHAR_UNITS="${CHAR_UNITS:-$CNVSRC_ROOT/datamodule/char_units.txt}"
CHAR_CHECKPOINT="${CHAR_CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SEED="${SEED:-20260626}"
C68C_OUT="${C68C_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_OUT/official_scale_splits_seed${SEED}}"
C68C_CHECKPOINT="${C68C_CHECKPOINT:-$C68C_OUT/scale30341_from_scale16k_best/best_valid_checkpoint.pt}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
CTC_TEMPERATURE="${CTC_TEMPERATURE:-1.0}"
CTC_BLANK_PENALTY="${CTC_BLANK_PENALTY:-0.0}"
CTC_PINYIN_BONUS="${CTC_PINYIN_BONUS:-0.0}"
CTC_EOS_PENALTY="${CTC_EOS_PENALTY:-0.0}"
CAL_CTC_TEMPERATURE="${CAL_CTC_TEMPERATURE:-0.8}"
CAL_CTC_BLANK_PENALTY="${CAL_CTC_BLANK_PENALTY:-0.0}"
CAL_CTC_PINYIN_BONUS="${CAL_CTC_PINYIN_BONUS:-0.5}"
CAL_CTC_EOS_PENALTY="${CAL_CTC_EOS_PENALTY:-0.0}"
C69E_BEST_PER="${C69E_BEST_PER:-0.7133318974800775}"
D0_MIN_LENGTH_RATIO="${D0_MIN_LENGTH_RATIO:-0.20}"
D0_MAX_SHORT_RATE="${D0_MAX_SHORT_RATE:-0.80}"
D3_LAUNCH_PER="${D3_LAUNCH_PER:-$C69E_BEST_PER}"
D2_EPOCHS="${D2_EPOCHS:-4}"
D3_EPOCHS="${D3_EPOCHS:-2}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\n" "$RUN_ID" "$ROOT" "$OUT"

UV_RUN=("$UV" run python)
UV_RUN_PYPINYIN=("$UV" run --with pypinyin python)
TRAIN16="$SPLIT_ROOT/data/train16.csv"
TRAINFULL="$SPLIT_ROOT/data/train30341.csv"
VALID="$SPLIT_ROOT/data/valid1959.csv"
REFS="$SPLIT_ROOT/data/pinyin_refs_c68c.csv"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$CHAR_UNITS" "$CHAR_CHECKPOINT" "$C68C_CHECKPOINT" \
  "$UNITS" "$TRAIN16" "$TRAINFULL" "$VALID" "$REFS" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  code/pinyin-vsr/scripts/build_char_to_pinyin_head.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

build_head() {
  local name="$1"
  local base_checkpoint="$2"
  local out_checkpoint="$OUT/head_transfer/${name}.pt"
  local audit="$OUT/head_transfer/${name}_audit.json"
  mkdir -p "$OUT/head_transfer"
  PYTHONUNBUFFERED=1 "${UV_RUN_PYPINYIN[@]}" code/pinyin-vsr/scripts/build_char_to_pinyin_head.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --source-char-checkpoint "$CHAR_CHECKPOINT" \
    --base-checkpoint "$base_checkpoint" \
    --fallback-pinyin-checkpoint "$C68C_CHECKPOINT" \
    --char-units-path "$CHAR_UNITS" \
    --pinyin-units-path "$UNITS" \
    --output-checkpoint "$out_checkpoint" \
    --output-audit "$audit" \
    --mtlalpha 1.0
}

eval_valid() {
  local name="$1"
  local checkpoint="$2"
  local temperature="${3:-$CTC_TEMPERATURE}"
  local blank_penalty="${4:-$CTC_BLANK_PENALTY}"
  local pinyin_bonus="${5:-$CTC_PINYIN_BONUS}"
  local eos_penalty="${6:-$CTC_EOS_PENALTY}"
  local run_dir="$OUT/$name"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN16" \
    --valid-csv "$VALID" \
    --test-csv "$VALID" \
    --refs-csv "$REFS" \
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

check_d0_health() {
  local name="$1"
  local metrics_path="$OUT/$name/metrics.json"
  if [[ ! -f "$metrics_path" ]]; then
    printf "D0_HEALTH missing_metrics %s\n" "$metrics_path"
    exit 3
  fi
  "${UV_RUN[@]}" - "$metrics_path" "$D0_MIN_LENGTH_RATIO" "$D0_MAX_SHORT_RATE" <<'PY'
import json
import sys
from pathlib import Path

metrics_path = Path(sys.argv[1])
min_len = float(sys.argv[2])
max_short = float(sys.argv[3])
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
invalid = float(metrics.get("invalid_pinyin_token_rate") or 0.0)
length = metrics.get("mean_hyp_ref_length_ratio")
short = metrics.get("short_hypothesis_rate")
length = None if length is None else float(length)
short = None if short is None else float(short)
status = "pass"
reasons = []
if invalid > 0.0:
    status = "fail"
    reasons.append(f"invalid_pinyin_token_rate={invalid}")
if length is None or length < min_len:
    status = "fail"
    reasons.append(f"mean_hyp_ref_length_ratio={length}")
if short is None or short > max_short:
    status = "fail"
    reasons.append(f"short_hypothesis_rate={short}")
payload = {
    "status": status,
    "metrics_path": str(metrics_path),
    "invalid_pinyin_token_rate": invalid,
    "mean_hyp_ref_length_ratio": length,
    "short_hypothesis_rate": short,
    "min_length_ratio": min_len,
    "max_short_hypothesis_rate": max_short,
    "reasons": reasons,
}
print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
(metrics_path.parent / "d0_health_check.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
if status != "pass":
    raise SystemExit(4)
PY
}

train_d2_head_only() {
  local checkpoint="$OUT/head_transfer/c68c_encoder_transferred_head.pt"
  local run_dir="$OUT/c69d2_head_only_from_c68c_encoder_transferred_head"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAINFULL" \
    --valid-csv "$VALID" \
    --test-csv "$VALID" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --epochs "$D2_EPOCHS" \
    --lr 0.0001 \
    --weight-decay 0.03 \
    --grad-clip 5.0 \
    --freeze-encoder-epochs 9999 \
    --trainable-scope output_layers_only \
    --freeze-batchnorm \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --decode-mode ctc_greedy \
    --mtlalpha 1.0 \
    --eval-every-epochs 1 \
    --eval-progress-every 250 \
    --early-stop-patience 1 \
    --save-best-checkpoint \
    --save-eval-checkpoints \
    --test-best-checkpoint
}

train_d3_top2() {
  local checkpoint="$OUT/c69d2_head_only_from_c68c_encoder_transferred_head/best_valid_checkpoint.pt"
  if [[ ! -f "$checkpoint" ]]; then
    printf "SKIP D3 missing D2 checkpoint %s\n" "$checkpoint"
    return 0
  fi
  local d2_metrics="$OUT/c69d2_head_only_from_c68c_encoder_transferred_head/metrics.json"
  if [[ ! -f "$d2_metrics" ]]; then
    printf "SKIP D3 missing D2 metrics %s\n" "$d2_metrics"
    return 0
  fi
  if ! "${UV_RUN[@]}" - "$d2_metrics" "$D3_LAUNCH_PER" <<'PY'
import json
import sys
from pathlib import Path

metrics = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
threshold = float(sys.argv[2])
best = metrics.get("best_valid_per")
if best is None:
    best = metrics.get("per")
best = None if best is None else float(best)
payload = {
    "status": "launch" if best is not None and best < threshold else "skip",
    "d2_best_per": best,
    "d3_launch_per": threshold,
}
print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
if payload["status"] != "launch":
    raise SystemExit(1)
PY
  then
    printf "SKIP D3 D2 did not beat launch threshold %s\n" "$D3_LAUNCH_PER"
    return 0
  fi
  local run_dir="$OUT/c69d3_top2_ctc_from_d2_best"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAINFULL" \
    --valid-csv "$VALID" \
    --test-csv "$VALID" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --epochs "$D3_EPOCHS" \
    --lr 0.000001 \
    --optimizer-profile c69_layerwise \
    --frontend-lr 0.000001 \
    --encoder-bottom-lr 0.000001 \
    --encoder-middle-lr 0.000001 \
    --encoder-top-lr 0.00001 \
    --head-lr 0.00005 \
    --weight-decay 0.03 \
    --grad-clip 5.0 \
    --freeze-encoder-epochs 0 \
    --trainable-scope top2_ctc_only \
    --freeze-batchnorm \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --decode-mode ctc_greedy \
    --mtlalpha 1.0 \
    --eval-every-epochs 1 \
    --eval-progress-every 250 \
    --early-stop-patience 1 \
    --save-best-checkpoint \
    --save-eval-checkpoints \
    --test-best-checkpoint
}

build_head "public_encoder_transferred_head" "$CHAR_CHECKPOINT"
build_head "c68c_encoder_transferred_head" "$C68C_CHECKPOINT"
eval_valid "c69d0_public_encoder_transferred_head_valid" "$OUT/head_transfer/public_encoder_transferred_head.pt"
eval_valid "c69d0_c68c_encoder_transferred_head_valid" "$OUT/head_transfer/c68c_encoder_transferred_head.pt"
check_d0_health "c69d0_c68c_encoder_transferred_head_valid"
eval_valid "c69d0_c68c_encoder_transferred_head_calibrated_valid" "$OUT/head_transfer/c68c_encoder_transferred_head.pt" "$CAL_CTC_TEMPERATURE" "$CAL_CTC_BLANK_PENALTY" "$CAL_CTC_PINYIN_BONUS" "$CAL_CTC_EOS_PENALTY"
train_d2_head_only
if [[ -f "$OUT/c69d2_head_only_from_c68c_encoder_transferred_head/best_valid_checkpoint.pt" ]]; then
  eval_valid "c69d2_head_only_best_calibrated_valid" "$OUT/c69d2_head_only_from_c68c_encoder_transferred_head/best_valid_checkpoint.pt" "$CAL_CTC_TEMPERATURE" "$CAL_CTC_BLANK_PENALTY" "$CAL_CTC_PINYIN_BONUS" "$CAL_CTC_EOS_PENALTY"
fi
train_d3_top2
if [[ -f "$OUT/c69d3_top2_ctc_from_d2_best/best_valid_checkpoint.pt" ]]; then
  eval_valid "c69d3_top2_best_calibrated_valid" "$OUT/c69d3_top2_ctc_from_d2_best/best_valid_checkpoint.pt" "$CAL_CTC_TEMPERATURE" "$CAL_CTC_BLANK_PENALTY" "$CAL_CTC_PINYIN_BONUS" "$CAL_CTC_EOS_PENALTY"
fi

"${UV_RUN[@]}" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for metrics_path in sorted(out.glob("*/metrics.json")):
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    name = metrics_path.parent.name
    eval_view = "secondary_calibrated" if "calibrated" in name else "primary_greedy"
    rows.append({
        "name": name,
        "eval_view": eval_view,
        "metrics_path": str(metrics_path),
        "per": metrics.get("per"),
        "best_valid_per": metrics.get("best_valid_per"),
        "invalid_pinyin_token_rate": metrics.get("invalid_pinyin_token_rate"),
        "short_hypothesis_rate": metrics.get("short_hypothesis_rate"),
        "mean_hyp_ref_length_ratio": metrics.get("mean_hyp_ref_length_ratio"),
        "checkpoint_path": metrics.get("best_checkpoint_path") or "",
    })
valid_rows = [row for row in rows if row.get("per") is not None]
primary_rows = [row for row in valid_rows if row.get("eval_view") == "primary_greedy"]
secondary_rows = [row for row in valid_rows if row.get("eval_view") == "secondary_calibrated"]
best = min(primary_rows, key=lambda row: float(row["per"])) if primary_rows else None
best_calibrated = min(secondary_rows, key=lambda row: float(row["per"])) if secondary_rows else None
summary = {
    "run_id": "C69D_char_to_pinyin_head_transfer",
    "status": "passed_valid_gate" if best and float(best["per"]) < 0.70 else ("completed_no_gate" if best else "empty"),
    "gate_valid_per": 0.70,
    "c69e_best_per": 0.7133318974800775,
    "best": best,
    "best_calibrated": best_calibrated,
    "rows": rows,
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
