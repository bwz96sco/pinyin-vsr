#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C38_cnvsrc2024_mixed_decoder_trainfit_gate}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="$MANIFEST_ROOT/cnvsrc_data"
TRAIN_CSV="$DATA_ROOT/chinese_lips_pinyin/train.csv"
UNITS="$MANIFEST_ROOT/tokenizer/pinyin_units.txt"
REFS="$MANIFEST_ROOT/pinyin_refs.csv"
SAME16_EPOCHS="${SAME16_EPOCHS:-80}"
SAME64_EPOCHS="${SAME64_EPOCHS:-80}"
DECODE_MODE="${DECODE_MODE:-beam}"
BEAM_SIZE="${BEAM_SIZE:-10}"
CTC_WEIGHT="${CTC_WEIGHT:-0.3}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DATA_ROOT" "$TRAIN_CSV" "$UNITS" "$REFS"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=C38_cnvsrc2024_mixed_decoder_trainfit_gate\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "config=%s\n" "$CONFIG"
  printf "decode_mode=%s\n" "$DECODE_MODE"
  printf "beam_size=%s\n" "$BEAM_SIZE"
  printf "ctc_weight=%s\n" "$CTC_WEIGHT"
  sha256sum "$CHECKPOINT"
  git -C "$CNVSRC_ROOT" rev-parse HEAD
  wc -l "$TRAIN_CSV"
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
  --seed 20260626
  --batch-size 1
  --eval-batch-size 1
  --max-frames 220
  --frame-size 88
  --video-reader opencv
  --cache-videos
  --decode-mode "$DECODE_MODE"
  --beam-size "$BEAM_SIZE"
  --ctc-weight "$CTC_WEIGHT"
  --lr 0.0001
  --weight-decay 0.03
  --freeze-encoder-epochs 1
  --trainable-scope all
  --eval-every-epochs 10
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
  local min_len="$4"
  local max_len="$5"
  "${UV_RUN[@]}" python - "$metrics" "$max_per" "$max_short" "$min_len" "$max_len" <<'PY'
import json
import sys

payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
per = payload.get("per")
short = payload.get("short_hypothesis_rate")
length = payload.get("mean_hyp_ref_length_ratio")
ok = (
    per is not None
    and short is not None
    and length is not None
    and float(per) <= float(sys.argv[2])
    and float(short) <= float(sys.argv[3])
    and float(sys.argv[4]) <= float(length) <= float(sys.argv[5])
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
import sys

out = Path(sys.argv[1])
summary = {
    "run_id": "C38_cnvsrc2024_mixed_decoder_trainfit_gate",
    "variants": [],
}
thresholds = [
    ("same16_mixed_e80_beam_ctc0p3", 0.05, 0.05, 0.90, 1.10),
    ("same64_mixed_from_same16_e80_beam_ctc0p3", 0.05, 0.05, 0.90, 1.10),
]
for name, max_per, max_short, min_len, max_len in thresholds:
    metrics_path = out / name / "metrics.json"
    item = {"name": name, "metrics_path": str(metrics_path), "exists": metrics_path.exists()}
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
        item.update(
            {
                "per": per,
                "short_hypothesis_rate": short,
                "mean_hyp_ref_length_ratio": length,
                "sequence_exact_rate": metrics.get("sequence_exact_rate"),
                "sample_count": metrics.get("sample_count"),
                "pass": passed,
                "max_per": max_per,
                "max_short_hypothesis_rate": max_short,
                "min_mean_hyp_ref_length_ratio": min_len,
                "max_mean_hyp_ref_length_ratio": max_len,
            }
        )
    summary["variants"].append(item)
summary["status"] = "passed" if all(item.get("pass") for item in summary["variants"]) else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY
}

run_variant same16_mixed_e80_beam_ctc0p3 "$CHECKPOINT" 16 "$SAME16_EPOCHS"
same16_gate="$(gate_pass "$OUT/same16_mixed_e80_beam_ctc0p3/metrics.json" 0.05 0.05 0.90 1.10)"
same16_per="$(metric_field "$OUT/same16_mixed_e80_beam_ctc0p3/metrics.json" per)"
if [[ "$same16_gate" != "pass" ]]; then
  printf "STOP after same16: gate=%s per=%s\n" "$same16_gate" "$same16_per" | tee -a "$OUT/runner.log"
  write_gate_summary
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
fi

run_variant same64_mixed_from_same16_e80_beam_ctc0p3 "$OUT/same16_mixed_e80_beam_ctc0p3/best_valid_checkpoint.pt" 64 "$SAME64_EPOCHS"
write_gate_summary
date -Iseconds > "$OUT/finished_at.txt"
