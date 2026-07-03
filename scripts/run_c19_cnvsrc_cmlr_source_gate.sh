#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C19_cnvsrc_cmlr_source_gate}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2023-pinyin}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2023/model_avg_last10_cncvs_4s_30s.pth}"
CMLR_MANIFEST_ROOT="${CMLR_MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4g_cmlr_avhubert_underfit_scale_gate/C00_cmlr_pinyin_manifest}"
DATA_ROOT="$CMLR_MANIFEST_ROOT/cnvsrc_data"
UNITS="$CMLR_MANIFEST_ROOT/tokenizer/pinyin_units.txt"
TRAIN_CSV="$DATA_ROOT/cmlr_pinyin/train.csv"
VALID_CSV="$DATA_ROOT/cmlr_pinyin/valid.csv"
TEST_CSV="$DATA_ROOT/cmlr_pinyin/test.csv"
REFS="$CMLR_MANIFEST_ROOT/pinyin_refs.csv"
EPOCHS="${EPOCHS:-25}"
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
GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C4g_cmlr_avhubert_underfit_scale_gate}"
GATE_BASELINE_TEST_PER="${GATE_BASELINE_TEST_PER:-0.9506849315068493}"
GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.10}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DATA_ROOT" "$UNITS" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=C19_cnvsrc_cmlr_source_gate\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "cmlr_manifest_root=%s\n" "$CMLR_MANIFEST_ROOT"
  printf "epochs=%s\n" "$EPOCHS"
  printf "eval_every_epochs=%s\n" "$EVAL_EVERY_EPOCHS"
  printf "max_frames=%s\n" "$MAX_FRAMES"
  printf "lr=%s\n" "$LR"
  printf "freeze_encoder_epochs=%s\n" "$FREEZE_ENCODER_EPOCHS"
  printf "trainable_scope=%s\n" "$TRAINABLE_SCOPE"
  printf "gate_baseline_name=%s\n" "$GATE_BASELINE_NAME"
  printf "gate_baseline_test_per=%s\n" "$GATE_BASELINE_TEST_PER"
  sha256sum "$CHECKPOINT"
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS"
  cat "$CMLR_MANIFEST_ROOT/manifest_summary.json"
} | tee "$OUT/preflight.log"

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with opencv-python-headless --with numpy --with torch --with torchvision)
RUN_DIR="$OUT/cmlr512_valid128_test128_mtlalpha1_e${EPOCHS}_${TRAINABLE_SCOPE}_ctcgreedy"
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

"${UV_RUN[@]}" python - "$OUT" "$RUN_DIR" "$GATE_MAX_TEST_PER" "$GATE_MAX_SHORT_HYPOTHESIS_RATE" "$GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO" "$GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO" "$GATE_BASELINE_NAME" "$GATE_BASELINE_TEST_PER" "$GATE_MIN_ABSOLUTE_IMPROVEMENT" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
max_test_per = float(sys.argv[3])
max_short = float(sys.argv[4])
min_ratio = float(sys.argv[5])
max_ratio = float(sys.argv[6])
baseline_name = sys.argv[7]
baseline_per = float(sys.argv[8])
min_improvement = float(sys.argv[9])
metrics_path = run_dir / "metrics.json"
summary = {
    "run_id": "C19_cnvsrc_cmlr_source_gate",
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
    improvement = None if per is None else baseline_per - float(per)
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
            "best_checkpoint_path": metrics.get("best_checkpoint_path"),
        }
    )
    summary["pass"] = (
        per is not None
        and short is not None
        and ratio is not None
        and float(per) <= max_test_per
        and float(short) <= max_short
        and min_ratio <= float(ratio) <= max_ratio
        and improvement is not None
        and improvement >= min_improvement
    )
else:
    summary["pass"] = False
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
