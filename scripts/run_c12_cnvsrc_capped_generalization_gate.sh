#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C12_cnvsrc_ctc_capped_generalization}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2023-pinyin}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2023/model_avg_last10_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="$MANIFEST_ROOT/cnvsrc_data"
SPLIT_ROOT="${SPLIT_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128}"
SPLIT_DATA="$SPLIT_ROOT/data"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_DATA/train512.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_DATA/valid128.csv}"
TEST_CSV="${TEST_CSV:-$SPLIT_DATA/test128.csv}"
REFS="${REFS:-$SPLIT_DATA/pinyin_refs_subset.csv}"
UNITS="$MANIFEST_ROOT/tokenizer/pinyin_units.txt"
EPOCHS="${EPOCHS:-40}"
MAX_FRAMES="${MAX_FRAMES:-220}"
LR="${LR:-0.0001}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS" "$UNITS"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=C12_cnvsrc_ctc_capped_generalization\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "epochs=%s\n" "$EPOCHS"
  printf "max_frames=%s\n" "$MAX_FRAMES"
  printf "lr=%s\n" "$LR"
  sha256sum "$CHECKPOINT"
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS"
} | tee "$OUT/preflight.log"

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with opencv-python-headless --with numpy --with torch --with torchvision)
RUN_DIR="$OUT/train512_valid128_test128_mtlalpha1_e${EPOCHS}_ctcgreedy"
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
  --seed 20260625 \
  --batch-size 1 \
  --eval-batch-size 1 \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --weight-decay 0.03 \
  --freeze-encoder-epochs 1 \
  --trainable-scope all \
  --max-frames "$MAX_FRAMES" \
  --frame-size 88 \
  --video-reader opencv \
  --cache-videos \
  --decode-mode ctc_greedy \
  --mtlalpha 1.0 \
  --eval-every-epochs 5 \
  --save-best-checkpoint \
  --test-best-checkpoint \
  2>&1 | tee "$RUN_DIR/train.log"

"${UV_RUN[@]}" python - "$OUT" "$RUN_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
metrics_path = run_dir / "metrics.json"
summary = {
    "run_id": "C12_cnvsrc_ctc_capped_generalization",
    "variant": run_dir.name,
    "metrics_path": str(metrics_path),
    "exists": metrics_path.exists(),
    "max_test_per": 0.50,
    "max_short_hypothesis_rate": 0.20,
    "min_mean_hyp_ref_length_ratio": 0.70,
    "max_mean_hyp_ref_length_ratio": 1.30,
}
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    per = metrics.get("per")
    short = metrics.get("short_hypothesis_rate")
    ratio = metrics.get("mean_hyp_ref_length_ratio")
    summary.update(
        {
            "per": per,
            "short_hypothesis_rate": short,
            "mean_hyp_ref_length_ratio": ratio,
            "sequence_exact_rate": metrics.get("sequence_exact_rate"),
            "best_valid_per": metrics.get("best_valid_per"),
            "best_valid_epoch": metrics.get("best_valid_epoch"),
            "sample_count": metrics.get("sample_count"),
        }
    )
    summary["pass"] = (
        per is not None
        and short is not None
        and ratio is not None
        and float(per) <= summary["max_test_per"]
        and float(short) <= summary["max_short_hypothesis_rate"]
        and summary["min_mean_hyp_ref_length_ratio"] <= float(ratio) <= summary["max_mean_hyp_ref_length_ratio"]
    )
else:
    summary["pass"] = False
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
