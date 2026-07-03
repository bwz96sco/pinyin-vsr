#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C22_cnvsrc_finetuned_trainfit_gate}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2023-pinyin}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="$MANIFEST_ROOT/cnvsrc_data"
TRAIN_CSV="$DATA_ROOT/chinese_lips_pinyin/train.csv"
UNITS="$MANIFEST_ROOT/tokenizer/pinyin_units.txt"
REFS="$MANIFEST_ROOT/pinyin_refs.csv"
SINGLE_CHECKPOINT="${SINGLE_CHECKPOINT:-models/cnvsrc2023/model_avg_last5_cncvs_cnvsrc-single.pth}"
MULTI_CHECKPOINT="${MULTI_CHECKPOINT:-models/cnvsrc2023/model_avg_last5_cncvs_cnvsrc-multi.pth}"
SAME16_EPOCHS="${SAME16_EPOCHS:-80}"
SAME64_EPOCHS="${SAME64_EPOCHS:-80}"
GATE_MAX_PER="${GATE_MAX_PER:-0.05}"
GATE_MAX_SHORT_RATE="${GATE_MAX_SHORT_RATE:-0.05}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$DATA_ROOT" "$TRAIN_CSV" "$UNITS" "$REFS" "$SINGLE_CHECKPOINT" "$MULTI_CHECKPOINT"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=C22_cnvsrc_finetuned_trainfit_gate\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "single_checkpoint=%s\n" "$SINGLE_CHECKPOINT"
  printf "multi_checkpoint=%s\n" "$MULTI_CHECKPOINT"
  printf "same16_epochs=%s\n" "$SAME16_EPOCHS"
  printf "same64_epochs=%s\n" "$SAME64_EPOCHS"
  printf "gate_max_per=%s\n" "$GATE_MAX_PER"
  printf "gate_max_short_rate=%s\n" "$GATE_MAX_SHORT_RATE"
  sha256sum "$SINGLE_CHECKPOINT" "$MULTI_CHECKPOINT"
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
  --seed 20260625
  --batch-size 1
  --eval-batch-size 1
  --max-frames 220
  --frame-size 88
  --video-reader opencv
  --cache-videos
  --decode-mode ctc_greedy
  --mtlalpha 1.0
  --lr 0.0001
  --weight-decay 0.03
  --freeze-encoder-epochs 1
  --trainable-scope all
  --eval-every-epochs 10
  --save-best-checkpoint
  --test-best-checkpoint
)

gate_pass() {
  local metrics="$1"
  "${UV_RUN[@]}" python - "$metrics" "$GATE_MAX_PER" "$GATE_MAX_SHORT_RATE" <<'PY'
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

run_trainfit_variant() {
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

run_candidate() {
  local label="$1"
  local checkpoint="$2"
  local same16_name="${label}_same16_mtlalpha1_e${SAME16_EPOCHS}_ctcgreedy"
  local same64_name="${label}_same64_from_same16_e${SAME64_EPOCHS}_ctcgreedy"
  run_trainfit_variant "$same16_name" "$checkpoint" 16 "$SAME16_EPOCHS"
  local same16_metrics="$OUT/$same16_name/metrics.json"
  local same16_gate
  same16_gate="$(gate_pass "$same16_metrics")"
  local same16_per
  same16_per="$(metric_field "$same16_metrics" per)"
  if [[ "$same16_gate" != "pass" ]]; then
    printf "STOP %s after same16: gate=%s per=%s\n" "$label" "$same16_gate" "$same16_per" | tee -a "$OUT/runner.log"
    return 0
  fi
  run_trainfit_variant "$same64_name" "$OUT/$same16_name/best_valid_checkpoint.pt" 64 "$SAME64_EPOCHS"
}

run_candidate cnvsrc_single "$SINGLE_CHECKPOINT"
run_candidate cnvsrc_multi "$MULTI_CHECKPOINT"

"${UV_RUN[@]}" python - "$OUT" "$GATE_MAX_PER" "$GATE_MAX_SHORT_RATE" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
max_per = float(sys.argv[2])
max_short = float(sys.argv[3])
items = []
for label in ("cnvsrc_single", "cnvsrc_multi"):
    variants = []
    for path in sorted(out.glob(f"{label}_same*_ctcgreedy/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        per = metrics.get("per")
        short = metrics.get("short_hypothesis_rate")
        ratio = metrics.get("mean_hyp_ref_length_ratio")
        variants.append(
            {
                "name": path.parent.name,
                "metrics_path": str(path),
                "per": per,
                "short_hypothesis_rate": short,
                "mean_hyp_ref_length_ratio": ratio,
                "sequence_exact_rate": metrics.get("sequence_exact_rate"),
                "sample_count": metrics.get("sample_count"),
                "pass": per is not None and short is not None and float(per) <= max_per and float(short) <= max_short,
                "best_checkpoint_path": metrics.get("best_checkpoint_path"),
            }
        )
    same16 = next((item for item in variants if "_same16_" in item["name"]), None)
    same64 = next((item for item in variants if "_same64_" in item["name"]), None)
    items.append(
        {
            "candidate": label,
            "variants": variants,
            "same16_pass": bool(same16 and same16.get("pass")),
            "same64_pass": bool(same64 and same64.get("pass")),
            "candidate_pass": bool(same16 and same16.get("pass") and same64 and same64.get("pass")),
        }
    )
summary = {
    "run_id": "C22_cnvsrc_finetuned_trainfit_gate",
    "gate_max_per": max_per,
    "gate_max_short_rate": max_short,
    "items": items,
    "pass": any(item["candidate_pass"] for item in items),
}
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
