#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
RUN_ID="${RUN_ID:-LRS3_road_trainfit}"
OUT="${1:-runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/${RUN_ID}}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/agentic_rl/vllm_qwen_env}"
UV="${UV:-$PYTHON_ENV/bin/uv}"

CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/auto_avsr-pinyin}"
MODEL_IMPL="${MODEL_IMPL:-autoavsr_conformer}"
MODEL_JSON="${MODEL_JSON:-}"
CHECKPOINT="${CHECKPOINT:-models/mpc001_lrs3/vsr_trlrs3_base.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SPLIT_ROOT="${SPLIT_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
TEST_CSV="${TEST_CSV:-$VALID_CSV}"
REFS_CSV="${REFS_CSV:-}"

DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-20260701}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-2000}"
MAX_VALID_SAMPLES="${MAX_VALID_SAMPLES:-500}"
MAX_TEST_SAMPLES="${MAX_TEST_SAMPLES:-500}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LR="${LR:-0.0001}"
FRONTEND_LR="${FRONTEND_LR:-0.000005}"
ENCODER_BOTTOM_LR="${ENCODER_BOTTOM_LR:-0.00001}"
ENCODER_MIDDLE_LR="${ENCODER_MIDDLE_LR:-0.00005}"
ENCODER_TOP_LR="${ENCODER_TOP_LR:-0.0001}"
HEAD_LR="${HEAD_LR:-0.001}"
MTLALPHA="${MTLALPHA:-1.0}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.10}"
MIN_LR_SCALE="${MIN_LR_SCALE:-0.01}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
EVAL_PROGRESS_EVERY="${EVAL_PROGRESS_EVERY:-250}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\ncheckpoint=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$CHECKPOINT"

if [[ -z "$REFS_CSV" ]]; then
  if [[ -f "$SPLIT_ROOT/pinyin_refs_c68c.csv" ]]; then
    REFS_CSV="$SPLIT_ROOT/pinyin_refs_c68c.csv"
  else
    REFS_CSV="$MANIFEST_ROOT/pinyin_refs.csv"
  fi
fi

if [[ -d "$PYTHON_ENV" ]]; then
  # shellcheck disable=SC1091
  source "$PYTHON_ENV/bin/activate"
fi
if [[ ! -x "$UV" ]]; then
  if ! UV="$(command -v uv)"; then
    echo "MISSING uv"
    exit 2
  fi
fi
UV_RUN=("$UV" run --active --no-sync --no-project python)

REQUIRED_PATHS=(
  "$UV" "$CNVSRC_ROOT" "$CHECKPOINT" "$UNITS" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS_CSV"
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py
)
if [[ -n "$MODEL_JSON" ]]; then
  REQUIRED_PATHS+=("$MODEL_JSON")
fi
for path in "${REQUIRED_PATHS[@]}"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  date -Iseconds > "$OUT/preflight_finished_at.txt"
  exit 0
fi

TRAIN_DIR="$OUT/lrs3road_trainfit"
mkdir -p "$TRAIN_DIR"
PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --model-impl "$MODEL_IMPL" \
  --checkpoint-path "$CHECKPOINT" \
  --units-path "$UNITS" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAIN_CSV" \
  --valid-csv "$VALID_CSV" \
  --test-csv "$TEST_CSV" \
  --refs-csv "$REFS_CSV" \
  --output-dir "$TRAIN_DIR" \
  --device "$DEVICE" \
  --seed "$SEED" \
  --batch-size "$BATCH_SIZE" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --optimizer-profile c69_layerwise \
  --frontend-lr "$FRONTEND_LR" \
  --encoder-bottom-lr "$ENCODER_BOTTOM_LR" \
  --encoder-middle-lr "$ENCODER_MIDDLE_LR" \
  --encoder-top-lr "$ENCODER_TOP_LR" \
  --head-lr "$HEAD_LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --grad-clip "$GRAD_CLIP" \
  --freeze-encoder-epochs 0 \
  --trainable-scope all \
  --freeze-batchnorm \
  --max-train-samples "$MAX_TRAIN_SAMPLES" \
  --max-valid-samples "$MAX_VALID_SAMPLES" \
  --max-test-samples "$MAX_TEST_SAMPLES" \
  --max-frames "$MAX_FRAMES" \
  --frame-size "$FRAME_SIZE" \
  --video-reader opencv \
  --num-workers "$NUM_WORKERS" \
  --decode-mode ctc_greedy \
  --mtlalpha "$MTLALPHA" \
  --eval-every-epochs 1 \
  --eval-progress-every "$EVAL_PROGRESS_EVERY" \
  --lr-scheduler warmup_cosine \
  --warmup-ratio "$WARMUP_RATIO" \
  --min-lr-scale "$MIN_LR_SCALE" \
  --early-stop-patience "$EARLY_STOP_PATIENCE" \
  --save-best-checkpoint \
  --save-eval-checkpoints \
  --test-best-checkpoint

"${UV_RUN[@]}" - "$OUT" "$TRAIN_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
train_dir = Path(sys.argv[2])
metrics_path = train_dir / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
best_valid_per = metrics.get("best_valid_per", metrics.get("per"))
per_lt_1_epoch = None
log_path = train_dir / "training_log.csv"
if log_path.exists():
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_per = row.get("valid_per")
            if raw_per in (None, ""):
                continue
            try:
                valid_per = float(raw_per)
                epoch = int(row.get("epoch", "0"))
            except ValueError:
                continue
            if valid_per < 1.0:
                per_lt_1_epoch = epoch
                break
status = "completed_no_gate"
if per_lt_1_epoch is not None and per_lt_1_epoch <= 5:
    status = "passed_trainfit_gate"
summary = {
    "run_id": "LRS3_road_trainfit",
    "status": status,
    "success_criteria": {"best_valid_per_lt": 1.0, "epochs_expected_within": 5},
    "best_valid_per": best_valid_per,
    "per_lt_1_epoch": per_lt_1_epoch,
    "checkpoint_path": metrics.get("best_checkpoint_path"),
    "train_dir": str(train_dir),
    "next_action": "report_trainfit_results_before_full_training",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
