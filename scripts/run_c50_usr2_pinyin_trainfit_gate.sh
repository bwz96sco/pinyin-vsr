#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C50_usr2_pinyin_tiny_trainfit_gate}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
UV_RUN=("$UV" run --python .venv-avhubert/bin/python)
USR2_ROOT="${USR2_ROOT:-code/worktrees/usr2}"
CHECKPOINT="${CHECKPOINT:-models/usr2/usr2_huge_ssl.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
LABEL_DIR="$DATA_ROOT/chinese_lips_pinyin"
TRAIN_CSV="${TRAIN_CSV:-$LABEL_DIR/train.csv}"
VALID_CSV="${VALID_CSV:-$LABEL_DIR/train.csv}"
TEST_CSV="${TEST_CSV:-$LABEL_DIR/train.csv}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$USR2_ROOT" "$CHECKPOINT" "$MANIFEST_ROOT" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=C50_usr2_pinyin_tiny_trainfit_gate\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "usr2_root=%s\n" "$USR2_ROOT"
  git -C "$USR2_ROOT" rev-parse HEAD
  printf "checkpoint=%s\n" "$CHECKPOINT"
  sha256sum "$CHECKPOINT"
  wc -l "$TRAIN_CSV"
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
} | tee "$OUT/preflight.log"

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

run_trainfit() {
  local name="$1"
  local samples="$2"
  local epochs="$3"
  local success_per="$4"
  local -a extra_checkpoint=()
  if (( $# > 4 )); then
    extra_checkpoint=("${@:5}")
  fi
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  local -a cmd=(
    "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_usr2_pinyin_ctc.py
    --usr2-root "$USR2_ROOT" \
    --checkpoint-path "$CHECKPOINT" \
    --backbone huge \
    --manifest-root "$MANIFEST_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$TEST_CSV" \
    --output-dir "$dir" \
    --feature-cache-dir "$OUT/feature_cache_${samples}" \
    --device cuda \
    --seed 20260626 \
    --max-train-samples "$samples" \
    --max-valid-samples "$samples" \
    --max-test-samples "$samples" \
    --batch-size 4 \
    --eval-batch-size 4 \
    --epochs "$epochs" \
    --lr 0.001 \
    --weight-decay 0.00001 \
    --max-frames 160 \
    --num-workers 0 \
    --head-type bigru \
    --head-hidden-dim 768 \
    --head-dropout 0.2 \
    --blank-bias -2.0 \
    --save-best-checkpoint \
    --test-best-checkpoint \
    --success-per "$success_per" \
    --success-short-hyp-rate 0.05 \
    --min-length-ratio 0.90 \
    --max-length-ratio 1.10 \
    --disable-collapse-stop
  )
  if (( ${#extra_checkpoint[@]} > 0 )); then
    cmd+=("${extra_checkpoint[@]}")
  fi
  PYTHONUNBUFFERED=1 "${cmd[@]}" 2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

write_gate_summary() {
  "${UV_RUN[@]}" python - "$OUT" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
thresholds = [
    ("same16_usr2_huge_ssl_frozen_bigru", 0.05, 0.05, 0.90, 1.10, "strict_same16_gate"),
    ("same64_usr2_huge_ssl_from_same16_bigru", 0.10, 0.05, 0.90, 1.10, "same64_max_gate"),
]
summary = {"run_id": "C50_usr2_pinyin_tiny_trainfit_gate", "variants": []}
for name, max_per, max_short, min_len, max_len, gate_name in thresholds:
    metrics_path = out / name / "metrics.json"
    item = {"name": name, "gate_name": gate_name, "metrics_path": str(metrics_path), "exists": metrics_path.exists()}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        per = metrics.get("per")
        short = metrics.get("short_hypothesis_rate")
        length = metrics.get("mean_hyp_ref_length_ratio")
        passed = (
            per is not None
            and short is not None
            and length is not None
            and float(per) <= max_per
            and float(short) <= max_short
            and min_len <= float(length) <= max_len
        )
        item.update({
            "per": per,
            "short_hypothesis_rate": short,
            "mean_hyp_ref_length_ratio": length,
            "sequence_exact_rate": metrics.get("sequence_exact_rate"),
            "sample_count": metrics.get("sample_count"),
            "best_valid_per": metrics.get("best_valid_per"),
            "best_valid_epoch": metrics.get("best_valid_epoch"),
            "pass": passed,
            "max_per": max_per,
            "max_short_hypothesis_rate": max_short,
            "min_mean_hyp_ref_length_ratio": min_len,
            "max_mean_hyp_ref_length_ratio": max_len,
        })
    summary["variants"].append(item)
summary["status"] = "passed" if all(item.get("pass") for item in summary["variants"]) else "failed_or_incomplete"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY
}

run_trainfit same16_usr2_huge_ssl_frozen_bigru 16 40 0.05

same16_verdict="$(metric_field "$OUT/same16_usr2_huge_ssl_frozen_bigru/metrics.json" verdict)"
same16_per="$(metric_field "$OUT/same16_usr2_huge_ssl_frozen_bigru/metrics.json" per)"
if [[ "$same16_verdict" != "pass" ]]; then
  printf "STOP after same16: verdict=%s per=%s\n" "$same16_verdict" "$same16_per" | tee -a "$OUT/runner.log"
  write_gate_summary
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
fi

run_trainfit same64_usr2_huge_ssl_from_same16_bigru 64 60 0.10 \
  --head-checkpoint "$OUT/same16_usr2_huge_ssl_frozen_bigru/best_head.pt"

write_gate_summary
date -Iseconds > "$OUT/finished_at.txt"
