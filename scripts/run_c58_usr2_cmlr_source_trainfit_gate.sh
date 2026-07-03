#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-C58_usr2_cmlr_source_trainfit_gate}"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/$RUN_ID}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
UV_RUN=("$UV" run --python .venv-avhubert/bin/python)
USR2_ROOT="${USR2_ROOT:-code/worktrees/usr2}"
CHECKPOINT="${CHECKPOINT:-models/usr2/usr2_huge_ssl.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4g_cmlr_avhubert_underfit_scale_gate/C00_cmlr_pinyin_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
LABEL_DIR="$DATA_ROOT/cmlr_pinyin"
TRAIN_CSV="${TRAIN_CSV:-$LABEL_DIR/train.csv}"
VALID_CSV="${VALID_CSV:-$TRAIN_CSV}"
TEST_CSV="${TEST_CSV:-$TRAIN_CSV}"
REFS="${REFS:-$MANIFEST_ROOT/pinyin_refs.csv}"
MAX_FRAMES="${MAX_FRAMES:-160}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$USR2_ROOT" "$CHECKPOINT" "$MANIFEST_ROOT" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=%s\n" "$RUN_ID"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "usr2_root=%s\n" "$USR2_ROOT"
  git -C "$USR2_ROOT" rev-parse HEAD
  printf "checkpoint=%s\n" "$CHECKPOINT"
  sha256sum "$CHECKPOINT"
  printf "manifest_root=%s\n" "$MANIFEST_ROOT"
  printf "data_root=%s\n" "$DATA_ROOT"
  printf "train_csv=%s\n" "$TRAIN_CSV"
  printf "refs=%s\n" "$REFS"
  printf "max_frames=%s\n" "$MAX_FRAMES"
  wc -l "$TRAIN_CSV" "$REFS"
  test -f "$MANIFEST_ROOT/manifest_summary.json" && cat "$MANIFEST_ROOT/manifest_summary.json"
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true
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

run_probe() {
  local dir="$OUT/probe_usr2_cmlr_source"
  mkdir -p "$dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_usr2_pinyin_ctc.py \
    --usr2-root "$USR2_ROOT" \
    --checkpoint-path "$CHECKPOINT" \
    --backbone huge \
    --manifest-root "$MANIFEST_ROOT" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$TEST_CSV" \
    --refs-csv "$REFS" \
    --output-dir "$dir" \
    --feature-cache-dir "$OUT/feature_cache_probe" \
    --device cuda \
    --seed 20260626 \
    --max-train-samples 2 \
    --max-valid-samples 2 \
    --max-test-samples 2 \
    --batch-size 1 \
    --eval-batch-size 1 \
    --epochs 1 \
    --lr 0.001 \
    --weight-decay 0.00001 \
    --max-frames "$MAX_FRAMES" \
    --num-workers 0 \
    --head-type bigru \
    --head-hidden-dim 768 \
    --head-dropout 0.2 \
    --blank-bias -2.0 \
    --probe-only 2>&1 | tee "$dir/probe.log"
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
    --usr2-root "$USR2_ROOT"
    --checkpoint-path "$CHECKPOINT"
    --backbone huge
    --manifest-root "$MANIFEST_ROOT"
    --data-root "$DATA_ROOT"
    --train-csv "$TRAIN_CSV"
    --valid-csv "$VALID_CSV"
    --test-csv "$TEST_CSV"
    --refs-csv "$REFS"
    --output-dir "$dir"
    --feature-cache-dir "$OUT/feature_cache_${samples}"
    --device cuda
    --seed 20260626
    --max-train-samples "$samples"
    --max-valid-samples "$samples"
    --max-test-samples "$samples"
    --batch-size 4
    --eval-batch-size 4
    --epochs "$epochs"
    --lr 0.001
    --weight-decay 0.00001
    --max-frames "$MAX_FRAMES"
    --num-workers 0
    --head-type bigru
    --head-hidden-dim 768
    --head-dropout 0.2
    --blank-bias -2.0
    --save-best-checkpoint
    --test-best-checkpoint
    --success-per "$success_per"
    --success-short-hyp-rate 0.05
    --min-length-ratio 0.90
    --max-length-ratio 1.10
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
    ("same16_usr2_cmlr_source_frozen_bigru", 0.05, 0.05, 0.90, 1.10, "strict_same16_gate"),
    ("same64_usr2_cmlr_source_from_same16_bigru", 0.05, 0.05, 0.90, 1.10, "strict_same64_gate"),
]
summary = {"run_id": "C58_usr2_cmlr_source_trainfit_gate", "variants": []}
probe_path = out / "probe_usr2_cmlr_source" / "probe.json"
summary["probe_path"] = str(probe_path)
summary["probe_pass"] = False
if probe_path.exists():
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    summary["probe_status"] = probe.get("status")
    summary["probe_input_shape"] = probe.get("input_shape")
    summary["probe_logits_shape"] = probe.get("logits_shape")
    summary["probe_pass"] = probe.get("status") == "pass"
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
summary["pass"] = bool(summary["probe_pass"]) and all(item.get("pass") for item in summary["variants"])
summary["status"] = "passed" if summary["pass"] else "failed_or_incomplete"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY
}

run_probe
run_trainfit same16_usr2_cmlr_source_frozen_bigru 16 40 0.05

same16_verdict="$(metric_field "$OUT/same16_usr2_cmlr_source_frozen_bigru/metrics.json" verdict)"
same16_per="$(metric_field "$OUT/same16_usr2_cmlr_source_frozen_bigru/metrics.json" per)"
if [[ "$same16_verdict" != "pass" ]]; then
  printf "STOP after same16: verdict=%s per=%s\n" "$same16_verdict" "$same16_per" | tee -a "$OUT/runner.log"
  write_gate_summary
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
fi

run_trainfit same64_usr2_cmlr_source_from_same16_bigru 64 60 0.05 \
  --head-checkpoint "$OUT/same16_usr2_cmlr_source_frozen_bigru/best_head.pt"

write_gate_summary
date -Iseconds > "$OUT/finished_at.txt"
