#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
RUN_ID="${RUN_ID:-LRS3_road_full}"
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
SHUFFLED_VALID_CSV="${SHUFFLED_VALID_CSV:-$SPLIT_ROOT/valid1959_shuffled_video.csv}"
REFS_CSV="${REFS_CSV:-}"
SHUFFLED_REFS_CSV="${SHUFFLED_REFS_CSV:-$SPLIT_ROOT/pinyin_refs_valid_shuffled_video.csv}"
TRAINFIT_SUMMARY="${TRAINFIT_SUMMARY:-runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/LRS3_road_trainfit/gate_summary.json}"

DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-20260701}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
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
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-5}"
EVAL_PROGRESS_EVERY="${EVAL_PROGRESS_EVERY:-250}"
REQUIRE_TRAINFIT_PASS="${REQUIRE_TRAINFIT_PASS:-1}"
RUN_SHUFFLED_EVAL="${RUN_SHUFFLED_EVAL:-1}"
AVERAGE_TOP_K="${AVERAGE_TOP_K:-5}"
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
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py code/pinyin-vsr/scripts/average_cnvsrc_checkpoints.py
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

if [[ "$RUN_SHUFFLED_EVAL" == "1" ]]; then
  for path in "$SHUFFLED_VALID_CSV" "$SHUFFLED_REFS_CSV"; do
    if [[ ! -e "$path" ]]; then
      printf "MISSING %s\n" "$path"
      exit 2
    fi
  done
fi

if [[ "$REQUIRE_TRAINFIT_PASS" == "1" ]]; then
  if [[ ! -f "$TRAINFIT_SUMMARY" ]]; then
    printf "MISSING trainfit gate summary %s\n" "$TRAINFIT_SUMMARY"
    exit 2
  fi
  "${UV_RUN[@]}" - "$TRAINFIT_SUMMARY" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if summary.get("status") != "passed_trainfit_gate":
    raise SystemExit(f"trainfit gate not passed: {summary.get('status')}")
PY
fi

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  date -Iseconds > "$OUT/preflight_finished_at.txt"
  exit 0
fi

TRAIN_DIR="$OUT/lrs3road_full_train"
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
  --max-frames "$MAX_FRAMES" \
  --frame-size "$FRAME_SIZE" \
  --video-reader opencv \
  --num-workers "$NUM_WORKERS" \
  --augment-speed-perturb \
  --augment-spatial-jitter 3 \
  --augment-horizontal-flip \
  --augment-photometric 0.10 \
  --augment-temporal-mask 8 \
  --augment-debug-dir "$TRAIN_DIR/augment_debug_frames" \
  --augment-debug-samples 16 \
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

AVG_CHECKPOINT="$OUT/lrs3road_best${AVERAGE_TOP_K}_avg_checkpoint.pt"
AVG_AUDIT="$OUT/lrs3road_best${AVERAGE_TOP_K}_avg_audit.json"
if [[ -f "$TRAIN_DIR/eval_checkpoint_index.json" ]]; then
  "${UV_RUN[@]}" code/pinyin-vsr/scripts/average_cnvsrc_checkpoints.py \
    --run-dir "$TRAIN_DIR" \
    --top-k "$AVERAGE_TOP_K" \
    --output-checkpoint "$AVG_CHECKPOINT" \
    --output-audit "$AVG_AUDIT"
fi

if [[ "$RUN_SHUFFLED_EVAL" == "1" ]]; then
  SHUFFLED_DIR="$OUT/lrs3road_best_valid_shuffled_video"
  BEST_CHECKPOINT="$TRAIN_DIR/best_valid_checkpoint.pt"
  mkdir -p "$SHUFFLED_DIR"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --model-impl "$MODEL_IMPL" \
    --checkpoint-path "$BEST_CHECKPOINT" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$SHUFFLED_VALID_CSV" \
    --refs-csv "$SHUFFLED_REFS_CSV" \
    --output-dir "$SHUFFLED_DIR" \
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
fi

"${UV_RUN[@]}" - "$OUT" "$TRAIN_DIR" "${SHUFFLED_DIR:-}" "$AVG_AUDIT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
train_dir = Path(sys.argv[2])
shuffled_dir = Path(sys.argv[3]) if sys.argv[3] else None
avg_audit = Path(sys.argv[4])
metrics_path = train_dir / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
shuffled_metrics = {}
if shuffled_dir is not None and (shuffled_dir / "metrics.json").exists():
    shuffled_metrics = json.loads((shuffled_dir / "metrics.json").read_text(encoding="utf-8"))
avg = json.loads(avg_audit.read_text(encoding="utf-8")) if avg_audit.exists() else {}
valid_per = metrics.get("best_valid_per", metrics.get("per"))
shuffled_per = shuffled_metrics.get("per")
summary = {
    "run_id": "LRS3_road_full",
    "status": "completed_full_training",
    "valid_per": valid_per,
    "test_per": metrics.get("test_per", metrics.get("per")),
    "shuffled_valid_per": shuffled_per,
    "visual_margin": None if valid_per is None or shuffled_per is None else float(shuffled_per) - float(valid_per),
    "cnvsrc_road_c71e_valid_per": 0.6161,
    "best_checkpoint_path": metrics.get("best_checkpoint_path"),
    "averaged_checkpoint_path": avg.get("output_checkpoint"),
    "averaging_audit": str(avg_audit) if avg else None,
    "train_dir": str(train_dir),
    "next_action": "compare_against_C71E_and_prepare_gate_report",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
