#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
CAMPAIGN="${CAMPAIGN:-pinyin-vsr-xmyf22-checkpoint-scout-2026}"
ROUTE_ID="${ROUTE_ID:-checkpoint-scout}"
RUN_ID="${RUN_ID:-${ROUTE_ID}}"
OUT="${1:-runs/experiments/${CAMPAIGN}/${RUN_ID}}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/agentic_rl/vllm_qwen_env}"
UV="${UV:-$PYTHON_ENV/bin/uv}"

CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
MODEL_IMPL="${MODEL_IMPL:-cnvsrc_transformer}"
CONFIG_PATH="${CONFIG_PATH:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MODEL_JSON="${MODEL_JSON:-}"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
CHECKPOINT_SOURCE="${CHECKPOINT_SOURCE:-unknown}"
CHECKPOINT_TRAINING_DATA="${CHECKPOINT_TRAINING_DATA:-unknown}"

MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SPLIT_ROOT="${SPLIT_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$TRAIN_CSV}"
TEST_CSV="${TEST_CSV:-$TRAIN_CSV}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"

DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-20260703}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PROBE_SAMPLES="${PROBE_SAMPLES:-1}"
TRAINFIT_SAMPLES="${TRAINFIT_SAMPLES:-64}"
EPOCHS="${EPOCHS:-8}"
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
EVAL_PROGRESS_EVERY="${EVAL_PROGRESS_EVERY:-64}"
RUN_PROBE="${RUN_PROBE:-1}"
RUN_TRAINFIT="${RUN_TRAINFIT:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroute_id=%s\nroot=%s\nout=%s\ncheckpoint=%s\n" "$RUN_ID" "$ROUTE_ID" "$ROOT" "$OUT" "$CHECKPOINT"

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
if [[ -n "$CONFIG_PATH" ]]; then
  REQUIRED_PATHS+=("$CONFIG_PATH")
fi
if [[ -n "$MODEL_JSON" ]]; then
  REQUIRED_PATHS+=("$MODEL_JSON")
fi
for path in "${REQUIRED_PATHS[@]}"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

CHECKPOINT_SHA256="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
cat > "$OUT/checkpoint_inventory.json" <<JSON
{
  "run_id": "$RUN_ID",
  "route_id": "$ROUTE_ID",
  "checkpoint_path": "$CHECKPOINT",
  "checkpoint_sha256": "$CHECKPOINT_SHA256",
  "checkpoint_source": "$CHECKPOINT_SOURCE",
  "checkpoint_training_data": "$CHECKPOINT_TRAINING_DATA",
  "cnvsrc_root": "$CNVSRC_ROOT",
  "model_impl": "$MODEL_IMPL",
  "config_path": "$CONFIG_PATH",
  "model_json": "$MODEL_JSON",
  "units_path": "$UNITS",
  "train_csv": "$TRAIN_CSV",
  "valid_csv": "$VALID_CSV",
  "refs_csv": "$REFS_CSV",
  "mtlalpha": $MTLALPHA,
  "seed": $SEED
}
JSON

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  date -Iseconds > "$OUT/preflight_finished_at.txt"
  exit 0
fi

COMMON_ARGS=(
  --cnvsrc-root "$CNVSRC_ROOT"
  --model-impl "$MODEL_IMPL"
  --checkpoint-path "$CHECKPOINT"
  --units-path "$UNITS"
  --data-root "$DATA_ROOT"
  --train-csv "$TRAIN_CSV"
  --valid-csv "$VALID_CSV"
  --test-csv "$TEST_CSV"
  --refs-csv "$REFS_CSV"
  --device "$DEVICE"
  --seed "$SEED"
  --batch-size "$BATCH_SIZE"
  --eval-batch-size "$EVAL_BATCH_SIZE"
  --lr "$LR"
  --optimizer-profile c69_layerwise
  --frontend-lr "$FRONTEND_LR"
  --encoder-bottom-lr "$ENCODER_BOTTOM_LR"
  --encoder-middle-lr "$ENCODER_MIDDLE_LR"
  --encoder-top-lr "$ENCODER_TOP_LR"
  --head-lr "$HEAD_LR"
  --weight-decay "$WEIGHT_DECAY"
  --grad-clip "$GRAD_CLIP"
  --freeze-encoder-epochs 0
  --trainable-scope all
  --freeze-batchnorm
  --max-frames "$MAX_FRAMES"
  --frame-size "$FRAME_SIZE"
  --video-reader opencv
  --num-workers "$NUM_WORKERS"
  --decode-mode ctc_greedy
  --mtlalpha "$MTLALPHA"
  --eval-progress-every "$EVAL_PROGRESS_EVERY"
)
if [[ -n "$CONFIG_PATH" ]]; then
  COMMON_ARGS+=(--config-path "$CONFIG_PATH")
fi
if [[ -n "$MODEL_JSON" ]]; then
  COMMON_ARGS+=(--model-json "$MODEL_JSON")
fi

if [[ "$RUN_PROBE" == "1" ]]; then
  PROBE_DIR="$OUT/probe"
  mkdir -p "$PROBE_DIR"
  if [[ ! -f "$PROBE_DIR/probe.json" ]]; then
    PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
      "${COMMON_ARGS[@]}" \
      --output-dir "$PROBE_DIR" \
      --max-train-samples "$PROBE_SAMPLES" \
      --max-valid-samples "$PROBE_SAMPLES" \
      --max-test-samples "$PROBE_SAMPLES" \
      --epochs 1 \
      --probe-only
  else
    echo "skip_existing_probe $PROBE_DIR/probe.json"
  fi
fi

if [[ "$RUN_TRAINFIT" == "1" ]]; then
  TRAINFIT_DIR="$OUT/same64_trainfit"
  mkdir -p "$TRAINFIT_DIR"
  if [[ ! -f "$TRAINFIT_DIR/metrics.json" ]]; then
    PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
      "${COMMON_ARGS[@]}" \
      --output-dir "$TRAINFIT_DIR" \
      --max-train-samples "$TRAINFIT_SAMPLES" \
      --max-valid-samples "$TRAINFIT_SAMPLES" \
      --max-test-samples "$TRAINFIT_SAMPLES" \
      --epochs "$EPOCHS" \
      --eval-every-epochs 1 \
      --lr-scheduler warmup_cosine \
      --warmup-ratio "$WARMUP_RATIO" \
      --min-lr-scale "$MIN_LR_SCALE" \
      --early-stop-patience "$EARLY_STOP_PATIENCE" \
      --save-best-checkpoint \
      --save-eval-checkpoints \
      --test-best-checkpoint
  else
    echo "skip_existing_trainfit $TRAINFIT_DIR/metrics.json"
  fi
fi

"${UV_RUN[@]}" - "$OUT" "$ROUTE_ID" "$RUN_ID" <<'PY'
import json
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])
route_id = sys.argv[2]
run_id = sys.argv[3]
inventory = json.loads((out / "checkpoint_inventory.json").read_text(encoding="utf-8"))

probe_dir = out / "probe"
trainfit_dir = out / "same64_trainfit"
probe = json.loads((probe_dir / "probe.json").read_text(encoding="utf-8")) if (probe_dir / "probe.json").exists() else {}
load_audit = (
    json.loads((probe_dir / "checkpoint_load_audit.json").read_text(encoding="utf-8"))
    if (probe_dir / "checkpoint_load_audit.json").exists()
    else {}
)
metrics = json.loads((trainfit_dir / "metrics.json").read_text(encoding="utf-8")) if (trainfit_dir / "metrics.json").exists() else {}

valid_per = metrics.get("best_valid_per", metrics.get("per"))
test_per = metrics.get("test_per")
short_rate = metrics.get("short_hypothesis_rate")
length_ratio = metrics.get("mean_hyp_ref_length_ratio")
invalid_rate = metrics.get("invalid_pinyin_token_rate")

finite_loss = probe.get("status") == "pass" and math.isfinite(float(probe.get("loss", "nan")))
loaded = int(load_audit.get("loaded_tensor_count", 0) or 0)
shape_mismatch = int(load_audit.get("shape_mismatch_count", 0) or 0)
target = int(load_audit.get("target_tensor_count", 0) or 0)
load_ratio = loaded / target if target else 0.0

status = "failed"
reasons = []
if not finite_loss:
    reasons.append("probe_loss_not_finite_or_missing")
if load_ratio < 0.75:
    reasons.append(f"low_tensor_load_ratio:{load_ratio:.4f}")
if shape_mismatch > 10:
    reasons.append(f"too_many_shape_mismatches:{shape_mismatch}")
if valid_per is None:
    reasons.append("missing_trainfit_metrics")
if not reasons:
    status = "passed_same64_trainfit"

summary = {
    "run_id": run_id,
    "route_id": route_id,
    "status": status,
    "reasons": reasons,
    "checkpoint": inventory,
    "probe": {
        "status": probe.get("status"),
        "loss": probe.get("loss"),
        "loss_ctc": probe.get("loss_ctc"),
        "loss_att": probe.get("loss_att"),
        "decoder_acc": probe.get("decoder_acc"),
        "trainable_parameter_count": probe.get("trainable_parameter_count"),
        "video_reader_used": probe.get("video_reader_used"),
    },
    "checkpoint_load": {
        "source_tensor_count": load_audit.get("source_tensor_count"),
        "target_tensor_count": target,
        "loaded_tensor_count": loaded,
        "load_ratio": load_ratio,
        "missing_tensor_count": load_audit.get("missing_tensor_count"),
        "unexpected_tensor_count": load_audit.get("unexpected_tensor_count"),
        "shape_mismatch_count": shape_mismatch,
        "shape_mismatch_sample": load_audit.get("shape_mismatch_sample", [])[:10],
    },
    "same64_trainfit": {
        "best_valid_per": valid_per,
        "test_per": test_per,
        "best_valid_epoch": metrics.get("best_valid_epoch"),
        "short_hypothesis_rate": short_rate,
        "mean_hyp_ref_length_ratio": length_ratio,
        "invalid_pinyin_token_rate": invalid_rate,
        "best_checkpoint_path": metrics.get("best_checkpoint_path"),
        "metrics_path": str(trainfit_dir / "metrics.json") if (trainfit_dir / "metrics.json").exists() else "",
    },
    "next_action": "promote_to_train2048_valid512" if status == "passed_same64_trainfit" else "stop_route_until_checkpoint_or_wrapper_fixed",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
