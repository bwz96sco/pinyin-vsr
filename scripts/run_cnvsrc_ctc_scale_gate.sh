#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-CXX_cnvsrc_ctc_scale_gate}"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2023-pinyin}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2023/model_avg_last10_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="$MANIFEST_ROOT/cnvsrc_data"
UNITS="$MANIFEST_ROOT/tokenizer/pinyin_units.txt"
TRAIN_SIZE="${TRAIN_SIZE:-2048}"
VALID_SIZE="${VALID_SIZE:-256}"
TEST_SIZE="${TEST_SIZE:-256}"
SPLIT_ROOT="${SPLIT_ROOT:-$OUT/random_split_${TRAIN_SIZE}_${VALID_SIZE}_${TEST_SIZE}_seed${SEED:-20260625}}"
SPLIT_DATA="$SPLIT_ROOT/data"
TRAIN_CSV="$SPLIT_DATA/train${TRAIN_SIZE}.csv"
VALID_CSV="$SPLIT_DATA/valid${VALID_SIZE}.csv"
TEST_CSV="$SPLIT_DATA/test${TEST_SIZE}.csv"
REFS="$SPLIT_DATA/pinyin_refs_subset.csv"
EPOCHS="${EPOCHS:-15}"
MAX_FRAMES="${MAX_FRAMES:-220}"
LR="${LR:-0.0001}"
SEED="${SEED:-20260625}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-1}"
TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-all}"
GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.75}"
GATE_MAX_SHORT_HYPOTHESIS_RATE="${GATE_MAX_SHORT_HYPOTHESIS_RATE:-0.20}"
GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO:-0.70}"
GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO:-1.30}"
GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-}"
GATE_BASELINE_TEST_PER="${GATE_BASELINE_TEST_PER:-}"
GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DATA_ROOT" "$UNITS" code/pinyin-vsr/scripts/make_cnvsrc_disjoint_subset.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with opencv-python-headless --with numpy --with torch --with torchvision)

if [[ ! -f "$SPLIT_ROOT/split_audit.json" ]]; then
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/make_cnvsrc_disjoint_subset.py \
    --manifest-root "$MANIFEST_ROOT" \
    --output-dir "$SPLIT_ROOT" \
    --train-size "$TRAIN_SIZE" \
    --valid-size "$VALID_SIZE" \
    --test-size "$TEST_SIZE" \
    --seed "$SEED"
fi

for path in "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS" "$SPLIT_ROOT/split_audit.json"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=%s\n" "$RUN_ID"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "train_size=%s\n" "$TRAIN_SIZE"
  printf "valid_size=%s\n" "$VALID_SIZE"
  printf "test_size=%s\n" "$TEST_SIZE"
  printf "epochs=%s\n" "$EPOCHS"
  printf "eval_every_epochs=%s\n" "$EVAL_EVERY_EPOCHS"
  printf "max_frames=%s\n" "$MAX_FRAMES"
  printf "lr=%s\n" "$LR"
  printf "freeze_encoder_epochs=%s\n" "$FREEZE_ENCODER_EPOCHS"
  printf "trainable_scope=%s\n" "$TRAINABLE_SCOPE"
  printf "gate_max_test_per=%s\n" "$GATE_MAX_TEST_PER"
  printf "gate_baseline_name=%s\n" "$GATE_BASELINE_NAME"
  printf "gate_baseline_test_per=%s\n" "$GATE_BASELINE_TEST_PER"
  printf "gate_min_absolute_improvement=%s\n" "$GATE_MIN_ABSOLUTE_IMPROVEMENT"
  sha256sum "$CHECKPOINT"
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS"
  cat "$SPLIT_ROOT/split_audit.json"
} | tee "$OUT/preflight.log"

RUN_DIR="$OUT/train${TRAIN_SIZE}_valid${VALID_SIZE}_test${TEST_SIZE}_mtlalpha1_e${EPOCHS}_${TRAINABLE_SCOPE}_freeze${FREEZE_ENCODER_EPOCHS}_ctcgreedy"
mkdir -p "$RUN_DIR"

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" \
  python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$CHECKPOINT" \
  --units-path "$UNITS" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAIN_CSV" \
  --valid-csv "$VALID_CSV" \
  --test-csv "$TEST_CSV" \
  --refs-csv "$REFS" \
  --output-dir "$RUN_DIR" \
  --device cuda \
  --seed "$SEED" \
  --batch-size 1 \
  --eval-batch-size 1 \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --weight-decay 0.03 \
  --freeze-encoder-epochs "$FREEZE_ENCODER_EPOCHS" \
  --trainable-scope "$TRAINABLE_SCOPE" \
  --max-frames "$MAX_FRAMES" \
  --frame-size 88 \
  --video-reader opencv \
  --cache-videos \
  --decode-mode ctc_greedy \
  --mtlalpha 1.0 \
  --eval-every-epochs "$EVAL_EVERY_EPOCHS" \
  --save-best-checkpoint \
  --test-best-checkpoint \
  2>&1 | tee "$RUN_DIR/train.log"

"${UV_RUN[@]}" python - "$OUT" "$RUN_DIR" "$RUN_ID" "$GATE_MAX_TEST_PER" "$GATE_MAX_SHORT_HYPOTHESIS_RATE" "$GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO" "$GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO" "$GATE_BASELINE_NAME" "$GATE_BASELINE_TEST_PER" "$GATE_MIN_ABSOLUTE_IMPROVEMENT" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
run_id = sys.argv[3]
max_test_per = float(sys.argv[4])
max_short = float(sys.argv[5])
min_ratio = float(sys.argv[6])
max_ratio = float(sys.argv[7])
baseline_name = sys.argv[8]
baseline_per = None if sys.argv[9] == "" else float(sys.argv[9])
min_improvement = None if sys.argv[10] == "" else float(sys.argv[10])
metrics_path = run_dir / "metrics.json"
summary = {
    "run_id": run_id,
    "variant": run_dir.name,
    "metrics_path": str(metrics_path),
    "exists": metrics_path.exists(),
    "max_test_per": max_test_per,
    "max_short_hypothesis_rate": max_short,
    "min_mean_hyp_ref_length_ratio": min_ratio,
    "max_mean_hyp_ref_length_ratio": max_ratio,
    "baseline_name": baseline_name,
    "baseline_test_per": baseline_per,
    "min_absolute_improvement": min_improvement,
}
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    per = metrics.get("per")
    short = metrics.get("short_hypothesis_rate")
    ratio = metrics.get("mean_hyp_ref_length_ratio")
    improvement = None if per is None or baseline_per is None else baseline_per - float(per)
    summary.update(
        {
            "per": per,
            "short_hypothesis_rate": short,
            "mean_hyp_ref_length_ratio": ratio,
            "sequence_exact_rate": metrics.get("sequence_exact_rate"),
            "best_valid_per": metrics.get("best_valid_per"),
            "best_valid_epoch": metrics.get("best_valid_epoch"),
            "sample_count": metrics.get("sample_count"),
            "absolute_improvement": improvement,
        }
    )
    pass_core = (
        per is not None
        and short is not None
        and ratio is not None
        and float(per) <= max_test_per
        and float(short) <= max_short
        and min_ratio <= float(ratio) <= max_ratio
    )
    pass_improvement = True
    if baseline_per is not None and min_improvement is not None:
        pass_improvement = improvement is not None and improvement >= min_improvement
    summary["pass"] = pass_core and pass_improvement
else:
    summary["pass"] = False
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
