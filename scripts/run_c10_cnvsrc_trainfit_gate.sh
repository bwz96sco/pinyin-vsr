#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C10_cnvsrc_supervised_tiny_trainfit}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2023-pinyin}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2023/model_avg_last10_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="$MANIFEST_ROOT/cnvsrc_data"
TRAIN_CSV="$DATA_ROOT/chinese_lips_pinyin/train.csv"
VALID_CSV="$DATA_ROOT/chinese_lips_pinyin/valid.csv"
TEST_CSV="$DATA_ROOT/chinese_lips_pinyin/test.csv"
UNITS="$MANIFEST_ROOT/tokenizer/pinyin_units.txt"
REFS="$MANIFEST_ROOT/pinyin_refs.csv"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$UNITS" "$REFS"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=C10_cnvsrc_supervised_tiny_trainfit\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  sha256sum "$CHECKPOINT"
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV"
} | tee "$OUT/preflight.log"

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with opencv-python-headless --with numpy --with torch --with torchvision)

COMMON=(
  python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py
  --cnvsrc-root "$CNVSRC_ROOT"
  --config-path "$CONFIG"
  --units-path "$UNITS"
  --data-root "$DATA_ROOT"
  --train-csv "$TRAIN_CSV"
  --valid-csv "$TRAIN_CSV"
  --test-csv "$TRAIN_CSV"
  --refs-csv "$REFS"
  --device cuda
  --seed 20260625
  --batch-size 1
  --eval-batch-size 1
  --max-frames 220
  --frame-size 88
  --video-reader opencv
  --cache-videos
  --decode-mode ctc_greedy
  --eval-every-epochs 5
  --save-best-checkpoint
  --test-best-checkpoint
)

metric_field() {
  local metrics="$1"
  local field="$2"
  "${UV_RUN[@]}" python - "$metrics" "$field" <<'PY'
import json
import sys

payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
value = payload.get(sys.argv[2])
print("" if value is None else value)
PY
}

gate_pass() {
  local metrics="$1"
  local max_per="$2"
  local max_short="$3"
  "${UV_RUN[@]}" python - "$metrics" "$max_per" "$max_short" <<'PY'
import json
import sys

payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
per = payload.get("per")
short = payload.get("short_hypothesis_rate")
ok = (
    per is not None
    and short is not None
    and float(per) <= float(sys.argv[2])
    and float(short) <= float(sys.argv[3])
)
print("pass" if ok else "fail")
PY
}

run_variant() {
  local name="$1"
  local checkpoint="$2"
  local samples="$3"
  local epochs="$4"
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" "${COMMON[@]}" \
    --checkpoint-path "$checkpoint" \
    --output-dir "$dir" \
    --epochs "$epochs" \
    --max-train-samples "$samples" \
    --max-valid-samples "$samples" \
    --max-test-samples "$samples" \
    2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

write_gate_summary() {
  "${UV_RUN[@]}" python - "$OUT" <<'PY'
import json
from pathlib import Path

out = Path(__import__("sys").argv[1])
summary = {"run_id": "C10_cnvsrc_supervised_tiny_trainfit", "variants": []}
for name, max_per, max_short in [
    ("same16_fullcncvs_pretrain_e40_ctcgreedy", 0.05, 0.05),
    ("same64_curriculum_from_same16_e40_ctcgreedy", 0.05, 0.05),
]:
    metrics_path = out / name / "metrics.json"
    item = {"name": name, "metrics_path": str(metrics_path), "exists": metrics_path.exists()}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        item.update(
            {
                "per": metrics.get("per"),
                "short_hypothesis_rate": metrics.get("short_hypothesis_rate"),
                "sequence_exact_rate": metrics.get("sequence_exact_rate"),
                "sample_count": metrics.get("sample_count"),
                "pass": metrics.get("per") is not None
                and metrics.get("short_hypothesis_rate") is not None
                and float(metrics["per"]) <= max_per
                and float(metrics["short_hypothesis_rate"]) <= max_short,
                "max_per": max_per,
                "max_short_hypothesis_rate": max_short,
            }
        )
    summary["variants"].append(item)
summary["status"] = "passed" if all(item.get("pass") for item in summary["variants"]) else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY
}

run_variant same16_fullcncvs_pretrain_e40_ctcgreedy "$CHECKPOINT" 16 40
same16_gate="$(gate_pass "$OUT/same16_fullcncvs_pretrain_e40_ctcgreedy/metrics.json" 0.05 0.05)"
same16_per="$(metric_field "$OUT/same16_fullcncvs_pretrain_e40_ctcgreedy/metrics.json" per)"
if [[ "$same16_gate" != "pass" ]]; then
  printf "STOP after same16: gate=%s per=%s\n" "$same16_gate" "$same16_per" | tee -a "$OUT/runner.log"
  write_gate_summary
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
fi

run_variant same64_curriculum_from_same16_e40_ctcgreedy "$OUT/same16_fullcncvs_pretrain_e40_ctcgreedy/best_valid_checkpoint.pt" 64 40
write_gate_summary
date -Iseconds > "$OUT/finished_at.txt"
