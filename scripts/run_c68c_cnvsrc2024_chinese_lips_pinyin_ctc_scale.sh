#!/usr/bin/env bash
set -euo pipefail

RUN_ID="C68C_ctc_first_8k_to_full_scaling_run"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
EXPECTED_CHECKPOINT_SHA="${EXPECTED_CHECKPOINT_SHA:-79cb59044e925ce7583b46474ee17c84f938ea088861d33e4340614e1436104f}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
DATASET_NAME="${DATASET_NAME:-chinese_lips_pinyin}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SEED="${SEED:-20260626}"
SPLIT_ROOT="${SPLIT_ROOT:-$OUT/official_scale_splits_seed${SEED}}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
LR="${LR:-0.0001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-1}"
TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-all}"
SMOKE_EPOCHS="${SMOKE_EPOCHS:-80}"
SMOKE_MAX_FRAMES="${SMOKE_MAX_FRAMES:-220}"
SCALE2K_EPOCHS="${SCALE2K_EPOCHS:-6}"
SCALE8K_EPOCHS="${SCALE8K_EPOCHS:-6}"
SCALE16K_EPOCHS="${SCALE16K_EPOCHS:-4}"
FULL_EPOCHS="${FULL_EPOCHS:-3}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
BEAM_SIZE="${BEAM_SIZE:-10}"
GATE_VISUAL_MARGIN="${GATE_VISUAL_MARGIN:-0.03}"
GATE_INVALID_RATE="${GATE_INVALID_RATE:-0.05}"
GATE_MIN_LEN_RATIO="${GATE_MIN_LEN_RATIO:-0.70}"
GATE_MAX_LEN_RATIO="${GATE_MAX_LEN_RATIO:-1.30}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\n" "$RUN_ID"
printf "started_at=%s\n" "$(date -Iseconds)"
printf "root=%s\n" "$ROOT"
printf "out=%s\n" "$OUT"
printf "manifest_root=%s\n" "$MANIFEST_ROOT"
printf "checkpoint=%s\n" "$CHECKPOINT"
printf "seed=%s\n" "$SEED"
printf "max_frames=%s\n" "$MAX_FRAMES"

UV_RUN=("$UV" run python)

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$UNITS" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py code/pinyin-vsr/scripts/make_c68c_official_scale_splits.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

if [[ ! -f "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/train.csv" ]]; then
  if [[ -n "${CHINESE_LIPS_ROOT:-}" && -d "${CHINESE_LIPS_ROOT:-}" ]]; then
    printf "Full manifest missing; regenerating from CHINESE_LIPS_ROOT=%s\n" "$CHINESE_LIPS_ROOT"
    "${UV_RUN[@]}" --with pypinyin code/pinyin-vsr/scripts/prepare_cnvsrc_pinyin_manifest.py \
      --dataset-root "$CHINESE_LIPS_ROOT" \
      --output-dir "$MANIFEST_ROOT" \
      --extract-video \
      --vocab-source all
  else
    printf "MISSING full manifest and CHINESE_LIPS_ROOT not set\n"
    exit 2
  fi
fi

for path in "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/train.csv" "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/valid.csv" "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/test.csv" "$MANIFEST_ROOT/pinyin_refs.csv"; do
  if [[ ! -f "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

ACTUAL_SHA="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_CHECKPOINT_SHA" ]]; then
  printf "BAD_CHECKPOINT_SHA expected=%s actual=%s\n" "$EXPECTED_CHECKPOINT_SHA" "$ACTUAL_SHA"
  exit 2
fi

{
  printf "git_head="
  git rev-parse HEAD || true
  printf "cnvsrc_git_head="
  git -C "$CNVSRC_ROOT" rev-parse HEAD || true
  printf "checkpoint_sha=%s\n" "$ACTUAL_SHA"
  wc -l "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/train.csv" "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/valid.csv" "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/test.csv" "$UNITS"
  nvidia-smi || true
} | tee "$OUT/preflight.log"

"${UV_RUN[@]}" code/pinyin-vsr/scripts/make_c68c_official_scale_splits.py \
  --manifest-root "$MANIFEST_ROOT" \
  --output-dir "$SPLIT_ROOT" \
  --dataset-name "$DATASET_NAME" \
  --data-root "$DATA_ROOT" \
  --seed "$SEED" \
  --train-sizes 16 2000 8000 16000 30341 \
  2>&1 | tee "$OUT/split_build.log"

"${UV_RUN[@]}" - "$SPLIT_ROOT/split_audit.json" <<'PY'
import json
import sys
from pathlib import Path

audit = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if audit.get("verdict") != "pass":
    print(json.dumps(audit, indent=2), flush=True)
    raise SystemExit(2)
print(json.dumps({"split_audit": sys.argv[1], "verdict": audit.get("verdict")}, indent=2), flush=True)
PY

SPLIT_DATA="$SPLIT_ROOT/data"
TRAIN16="$SPLIT_DATA/train16.csv"
TRAIN2K="$SPLIT_DATA/train2000.csv"
TRAIN8K="$SPLIT_DATA/train8000.csv"
TRAIN16K="$SPLIT_DATA/train16000.csv"
TRAINFULL="$SPLIT_DATA/train30341.csv"
OFFICIAL_TRAIN="$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/train.csv"
OFFICIAL_REFS="$MANIFEST_ROOT/pinyin_refs.csv"
VALID="$SPLIT_DATA/valid1959.csv"
TEST="$SPLIT_DATA/test3908.csv"
VALID_SHUFFLED="$SPLIT_DATA/valid1959_shuffled_video.csv"
REFS="$SPLIT_DATA/pinyin_refs_c68c.csv"
SHUFFLED_REFS="$SPLIT_DATA/pinyin_refs_valid_shuffled_video.csv"

common_train_args=(
  --cnvsrc-root "$CNVSRC_ROOT"
  --config-path "$CONFIG"
  --units-path "$UNITS"
  --data-root "$DATA_ROOT"
  --device "$DEVICE"
  --seed "$SEED"
  --batch-size "$BATCH_SIZE"
  --eval-batch-size "$EVAL_BATCH_SIZE"
  --lr "$LR"
  --weight-decay "$WEIGHT_DECAY"
  --grad-clip "$GRAD_CLIP"
  --freeze-encoder-epochs "$FREEZE_ENCODER_EPOCHS"
  --trainable-scope "$TRAINABLE_SCOPE"
  --max-frames "$MAX_FRAMES"
  --frame-size "$FRAME_SIZE"
  --video-reader opencv
  --num-workers "$NUM_WORKERS"
  --decode-mode ctc_greedy
  --mtlalpha 1.0
  --eval-every-epochs "$EVAL_EVERY_EPOCHS"
  --eval-progress-every 250
  --save-best-checkpoint
  --test-best-checkpoint
)

run_loader_audit() {
  local run_dir="$OUT/preflight_loader_audit"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${common_train_args[@]}" \
    --checkpoint-path "$CHECKPOINT" \
    --train-csv "$TRAIN2K" \
    --valid-csv "$VALID" \
    --test-csv "$TEST" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --max-eval-batches 2 \
    --loader-audit-only
}

run_probe() {
  local run_dir="$OUT/preflight_probe"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${common_train_args[@]}" \
    --checkpoint-path "$CHECKPOINT" \
    --train-csv "$TRAIN2K" \
    --valid-csv "$VALID" \
    --test-csv "$VALID" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --probe-only
}

run_smoke_same16() {
  local run_dir="$OUT/smoke_same16_c32_recipe"
  mkdir -p "$run_dir"
  printf "stage=smoke_same16_c32_recipe started_at=%s checkpoint=%s epochs=%s max_frames=%s\n" "$(date -Iseconds)" "$CHECKPOINT" "$SMOKE_EPOCHS" "$SMOKE_MAX_FRAMES" | tee "$run_dir/stage.log"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$CHECKPOINT" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$OFFICIAL_TRAIN" \
    --valid-csv "$OFFICIAL_TRAIN" \
    --test-csv "$OFFICIAL_TRAIN" \
    --refs-csv "$OFFICIAL_REFS" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --epochs "$SMOKE_EPOCHS" \
    --lr "$LR" \
    --weight-decay "$WEIGHT_DECAY" \
    --grad-clip "$GRAD_CLIP" \
    --freeze-encoder-epochs "$FREEZE_ENCODER_EPOCHS" \
    --trainable-scope "$TRAINABLE_SCOPE" \
    --max-train-samples 16 \
    --max-valid-samples 16 \
    --max-test-samples 16 \
    --max-frames "$SMOKE_MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --cache-videos \
    --decode-mode ctc_greedy \
    --mtlalpha 1.0 \
    --eval-every-epochs 10 \
    --save-best-checkpoint \
    --test-best-checkpoint \
    2>&1 | tee "$run_dir/train.log"
  printf "stage=smoke_same16_c32_recipe finished_at=%s\n" "$(date -Iseconds)" | tee -a "$run_dir/stage.log"
}

run_train_stage() {
  local stage_name="$1"
  local train_csv="$2"
  local checkpoint="$3"
  local epochs="$4"
  local valid_csv="${5:-$VALID}"
  local test_csv="${6:-$valid_csv}"
  local run_dir="$OUT/$stage_name"
  mkdir -p "$run_dir"
  printf "stage=%s started_at=%s checkpoint=%s train_csv=%s epochs=%s\n" "$stage_name" "$(date -Iseconds)" "$checkpoint" "$train_csv" "$epochs" | tee "$run_dir/stage.log"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${common_train_args[@]}" \
    --checkpoint-path "$checkpoint" \
    --train-csv "$train_csv" \
    --valid-csv "$valid_csv" \
    --test-csv "$test_csv" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --epochs "$epochs" \
    2>&1 | tee "$run_dir/train.log"
  printf "stage=%s finished_at=%s\n" "$stage_name" "$(date -Iseconds)" | tee -a "$run_dir/stage.log"
}

run_eval() {
  local eval_name="$1"
  local checkpoint="$2"
  local eval_csv="$3"
  local refs_csv="$4"
  local decode_mode="$5"
  local ctc_weight="$6"
  local run_dir="$OUT/$eval_name"
  mkdir -p "$run_dir"
  local decode_args=(--decode-mode "$decode_mode")
  if [[ "$decode_mode" == "beam" ]]; then
    decode_args=(--decode-mode beam --beam-size "$BEAM_SIZE" --ctc-weight "$ctc_weight" --beam-maxlenratio 0.0 --beam-minlenratio 0.0)
  fi
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN16" \
    --valid-csv "$VALID" \
    --test-csv "$eval_csv" \
    --refs-csv "$refs_csv" \
    --output-dir "$run_dir" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --mtlalpha 1.0 \
    --eval-only \
    "${decode_args[@]}" \
    --eval-progress-every 250 \
    2>&1 | tee "$run_dir/eval.log"
}

run_decode_sweep() {
  local prefix="$1"
  local checkpoint="$2"
  run_eval "${prefix}_valid_greedy" "$checkpoint" "$VALID" "$REFS" ctc_greedy 1.0
  for weight in 1.0 0.9 0.7 0.5; do
    local safe_weight="${weight/./p}"
    run_eval "${prefix}_valid_beam_ctc${safe_weight}" "$checkpoint" "$VALID" "$REFS" beam "$weight"
  done
  "${UV_RUN[@]}" - "$OUT" "$prefix" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
prefix = sys.argv[2]
rows = []
for path in sorted(out.glob(f"{prefix}_valid_*/metrics.json")):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    rows.append(
        {
            "name": path.parent.name,
            "metrics_path": str(path),
            "per": metrics.get("per"),
            "decode_mode": metrics.get("decode_mode"),
            "ctc_weight": metrics.get("ctc_weight"),
            "short_hypothesis_rate": metrics.get("short_hypothesis_rate"),
            "mean_hyp_ref_length_ratio": metrics.get("mean_hyp_ref_length_ratio"),
            "invalid_pinyin_token_rate": metrics.get("invalid_pinyin_token_rate"),
            "cap_hit_rate": metrics.get("cap_hit_rate"),
        }
    )
valid_rows = [row for row in rows if row["per"] is not None]
best = min(valid_rows, key=lambda row: row["per"]) if valid_rows else None
summary = {"prefix": prefix, "rows": rows, "best": best}
(out / f"{prefix}_decode_sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY
}

run_loader_audit
run_probe

run_smoke_same16
"${UV_RUN[@]}" - "$OUT/smoke_same16_c32_recipe/metrics.json" <<'PY'
import json
import sys
from pathlib import Path

metrics = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
per = metrics.get("per")
short = metrics.get("short_hypothesis_rate")
ratio = metrics.get("mean_hyp_ref_length_ratio")
passed = per is not None and per <= 0.05 and short is not None and short <= 0.05 and ratio is not None and 0.90 <= ratio <= 1.10
print(json.dumps({"smoke_metrics": sys.argv[1], "per": per, "short": short, "ratio": ratio, "passed": passed}, indent=2), flush=True)
raise SystemExit(0 if passed else 2)
PY

run_train_stage "scale2k_from_cnvsrc2024" "$TRAIN2K" "$CHECKPOINT" "$SCALE2K_EPOCHS"
run_train_stage "scale8k_from_cnvsrc2024" "$TRAIN8K" "$CHECKPOINT" "$SCALE8K_EPOCHS"

BEST8="$OUT/scale8k_from_cnvsrc2024/best_valid_checkpoint.pt"
run_eval "scale8k_valid_shuffled_video_greedy" "$BEST8" "$VALID_SHUFFLED" "$SHUFFLED_REFS" ctc_greedy 1.0
run_eval "scale8k_train8k_free_run_greedy" "$BEST8" "$TRAIN8K" "$REFS" ctc_greedy 1.0

set +e
"${UV_RUN[@]}" - "$OUT" "$GATE_VISUAL_MARGIN" "$GATE_INVALID_RATE" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
visual_margin_gate = float(sys.argv[2])
invalid_gate = float(sys.argv[3])
min_ratio = float(sys.argv[4])
max_ratio = float(sys.argv[5])

def load(rel):
    return json.loads((out / rel / "metrics.json").read_text(encoding="utf-8"))

m2 = load("scale2k_from_cnvsrc2024")
m8 = load("scale8k_from_cnvsrc2024")
shuffled = load("scale8k_valid_shuffled_video_greedy")
train = load("scale8k_train8k_free_run_greedy")
per2 = m2.get("per")
per8 = m8.get("per")
shuf = shuffled.get("per")
invalid = m8.get("invalid_pinyin_token_rate")
ratio = m8.get("mean_hyp_ref_length_ratio")
visual_margin = None if per8 is None or shuf is None else shuf - per8
passed = (
    per2 is not None
    and per8 is not None
    and per8 < per2
    and visual_margin is not None
    and visual_margin >= visual_margin_gate
    and invalid is not None
    and invalid <= invalid_gate
    and ratio is not None
    and min_ratio <= ratio <= max_ratio
)
summary = {
    "run_id": "C68C_ctc_first_8k_to_full_scaling_run",
    "gate": "scale8k_continue_gate",
    "scale2k_valid_per": per2,
    "scale8k_valid_per": per8,
    "scale8k_shuffled_valid_per": shuf,
    "visual_margin": visual_margin,
    "train8k_free_run_per": train.get("per"),
    "invalid_pinyin_token_rate": invalid,
    "mean_hyp_ref_length_ratio": ratio,
    "cap_hit_rate": m8.get("cap_hit_rate"),
    "conditions": {
        "scale8k_improves_over_2k": per2 is not None and per8 is not None and per8 < per2,
        "visual_margin_at_least_gate": visual_margin is not None and visual_margin >= visual_margin_gate,
        "invalid_rate_at_most_gate": invalid is not None and invalid <= invalid_gate,
        "length_ratio_sane": ratio is not None and min_ratio <= ratio <= max_ratio,
    },
    "continue_to_16k_full": passed,
    "status": "passed_continue" if passed else "failed_stop",
}
(out / "scale8k_continue_gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
raise SystemExit(0 if passed else 10)
PY
gate_code=$?
set -e
if [[ "$gate_code" -eq 10 ]]; then
  printf "C68C stopped at 8k gate; no 16k/full/test run.\n"
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
elif [[ "$gate_code" -ne 0 ]]; then
  exit "$gate_code"
fi

run_train_stage "scale16k_from_scale8k_best" "$TRAIN16K" "$BEST8" "$SCALE16K_EPOCHS"
BEST16="$OUT/scale16k_from_scale8k_best/best_valid_checkpoint.pt"
run_train_stage "scale30341_from_scale16k_best" "$TRAINFULL" "$BEST16" "$FULL_EPOCHS"
BESTFULL="$OUT/scale30341_from_scale16k_best/best_valid_checkpoint.pt"

run_eval "scale30341_train_free_run_greedy" "$BESTFULL" "$TRAINFULL" "$REFS" ctc_greedy 1.0
run_eval "scale30341_valid_shuffled_video_greedy" "$BESTFULL" "$VALID_SHUFFLED" "$SHUFFLED_REFS" ctc_greedy 1.0
run_decode_sweep "scale30341" "$BESTFULL"

"${UV_RUN[@]}" - "$OUT/scale30341_decode_sweep_summary.json" "$OUT/final_test_command.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
best = summary.get("best") or {}
name = best.get("name", "")
decode_mode = best.get("decode_mode") or "ctc_greedy"
ctc_weight = best.get("ctc_weight")
payload = {"selected_valid_decode": best, "decode_mode": decode_mode, "ctc_weight": ctc_weight, "eval_name": "scale30341_final_official_test"}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2), flush=True)
PY

FINAL_MODE="$("${UV_RUN[@]}" - "$OUT/final_test_command.json" <<'PY'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["decode_mode"])
PY
)"
FINAL_WEIGHT="$("${UV_RUN[@]}" - "$OUT/final_test_command.json" <<'PY'
import json
import sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(payload.get("ctc_weight") if payload.get("ctc_weight") is not None else 1.0)
PY
)"
run_eval "scale30341_final_official_test" "$BESTFULL" "$TEST" "$REFS" "$FINAL_MODE" "$FINAL_WEIGHT"

"${UV_RUN[@]}" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
def load(rel):
    path = out / rel / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

summary = {
    "run_id": "C68C_ctc_first_8k_to_full_scaling_run",
    "status": "completed",
    "scale2k_valid": load("scale2k_from_cnvsrc2024"),
    "scale8k_valid": load("scale8k_from_cnvsrc2024"),
    "scale8k_gate": json.loads((out / "scale8k_continue_gate_summary.json").read_text(encoding="utf-8")),
    "scale16k_valid": load("scale16k_from_scale8k_best"),
    "scale30341_valid": load("scale30341_from_scale16k_best"),
    "scale30341_train_free_run": load("scale30341_train_free_run_greedy"),
    "scale30341_shuffled_valid": load("scale30341_valid_shuffled_video_greedy"),
    "scale30341_decode_sweep": json.loads((out / "scale30341_decode_sweep_summary.json").read_text(encoding="utf-8")),
    "official_test_once": load("scale30341_final_official_test"),
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({"gate_summary": str(out / "gate_summary.json"), "status": "completed"}, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
