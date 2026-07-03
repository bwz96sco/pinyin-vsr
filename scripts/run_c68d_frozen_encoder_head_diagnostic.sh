#!/usr/bin/env bash
set -euo pipefail

RUN_ID="C68D_frozen_encoder_head_diagnostic"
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
C68C_OUT="${C68C_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_OUT/official_scale_splits_seed${SEED}}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
LR="${LR:-0.0005}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-999}"
TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-all}"
FULL_EPOCHS="${FULL_EPOCHS:-20}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-2}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-4}"
LR_SCHEDULER="${LR_SCHEDULER:-warmup_cosine}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
MIN_LR_SCALE="${MIN_LR_SCALE:-0.10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
GATE_VALID_PER="${GATE_VALID_PER:-0.68}"
GATE_TRAIN_PER="${GATE_TRAIN_PER:-0.58}"
GATE_TRAIN_IMPROVE="${GATE_TRAIN_IMPROVE:-0.05}"
GATE_VISUAL_MARGIN="${GATE_VISUAL_MARGIN:-0.25}"
GATE_MIN_LEN_RATIO="${GATE_MIN_LEN_RATIO:-0.75}"
GATE_MAX_LEN_RATIO="${GATE_MAX_LEN_RATIO:-1.05}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\n" "$RUN_ID"
printf "started_at=%s\n" "$(date -Iseconds)"
printf "root=%s\n" "$ROOT"
printf "out=%s\n" "$OUT"
printf "checkpoint=%s\n" "$CHECKPOINT"
printf "c68c_out=%s\n" "$C68C_OUT"
printf "split_root=%s\n" "$SPLIT_ROOT"

UV_RUN=("$UV" run python)

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$UNITS" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  code/pinyin-vsr/scripts/make_c68c_official_scale_splits.py \
  code/pinyin-vsr/scripts/make_roi_audit_pack.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

for path in "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/train.csv" \
  "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/valid.csv" \
  "$MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/test.csv" \
  "$MANIFEST_ROOT/pinyin_refs.csv"; do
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

mkdir -p "$SPLIT_ROOT"
if [[ ! -f "$SPLIT_ROOT/data/train30341.csv" || ! -f "$SPLIT_ROOT/data/valid1959.csv" || ! -f "$SPLIT_ROOT/data/test3908.csv" ]]; then
  "${UV_RUN[@]}" code/pinyin-vsr/scripts/make_c68c_official_scale_splits.py \
    --manifest-root "$MANIFEST_ROOT" \
    --output-dir "$SPLIT_ROOT" \
    --dataset-name "$DATASET_NAME" \
    --data-root "$DATA_ROOT" \
    --seed "$SEED" \
    --train-sizes 16 2000 8000 16000 30341 \
    2>&1 | tee "$OUT/split_build.log"
fi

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

{
  printf "git_head="
  git rev-parse HEAD || true
  printf "cnvsrc_git_head="
  git -C "$CNVSRC_ROOT" rev-parse HEAD || true
  printf "checkpoint_sha=%s\n" "$ACTUAL_SHA"
  wc -l "$SPLIT_ROOT/data/train30341.csv" "$SPLIT_ROOT/data/valid1959.csv" "$SPLIT_ROOT/data/test3908.csv" "$UNITS"
  nvidia-smi || true
} | tee "$OUT/preflight.log"

SPLIT_DATA="$SPLIT_ROOT/data"
TRAIN16="$SPLIT_DATA/train16.csv"
TRAINFULL="$SPLIT_DATA/train30341.csv"
VALID="$SPLIT_DATA/valid1959.csv"
TEST="$SPLIT_DATA/test3908.csv"
VALID_SHUFFLED="$SPLIT_DATA/valid1959_shuffled_video.csv"
REFS="$SPLIT_DATA/pinyin_refs_c68c.csv"
SHUFFLED_REFS="$SPLIT_DATA/pinyin_refs_valid_shuffled_video.csv"

common_train_args=(
  --cnvsrc-root "$CNVSRC_ROOT"
  --config-path "$CONFIG"
  --checkpoint-path "$CHECKPOINT"
  --units-path "$UNITS"
  --data-root "$DATA_ROOT"
  --device "$DEVICE"
  --seed "$SEED"
  --batch-size "$BATCH_SIZE"
  --eval-batch-size "$EVAL_BATCH_SIZE"
  --lr "$LR"
  --lr-scheduler "$LR_SCHEDULER"
  --warmup-ratio "$WARMUP_RATIO"
  --min-lr-scale "$MIN_LR_SCALE"
  --early-stop-patience "$EARLY_STOP_PATIENCE"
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

run_eval() {
  local eval_name="$1"
  local checkpoint="$2"
  local eval_csv="$3"
  local refs_csv="$4"
  local run_dir="$OUT/$eval_name"
  mkdir -p "$run_dir"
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
    --decode-mode ctc_greedy \
    --eval-progress-every 250 \
    2>&1 | tee "$run_dir/eval.log"
}

if [[ -f "$C68C_OUT/scale30341_from_scale16k_best/best_valid_checkpoint.pt" ]]; then
  run_eval "c68c_final_official_test_greedy" "$C68C_OUT/scale30341_from_scale16k_best/best_valid_checkpoint.pt" "$TEST" "$REFS"
else
  printf "WARN missing C68C best checkpoint; skip C68C official-test closure\n"
fi

if [[ -f "$C68C_OUT/scale30341_from_scale16k_best/pinyin_predictions.csv" ]]; then
  "${UV_RUN[@]}" code/pinyin-vsr/scripts/make_roi_audit_pack.py \
    --split-root "$SPLIT_DATA" \
    --data-root "$DATA_ROOT" \
    --predictions-csv "$C68C_OUT/scale30341_from_scale16k_best/pinyin_predictions.csv" \
    --output-dir "$OUT/roi_audit" \
    --seed "$SEED" \
    2>&1 | tee "$OUT/roi_audit.log"
else
  printf "WARN missing C68C predictions; skip ROI audit pack\n"
fi

mkdir -p "$OUT/probe_frozen_head"
PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${common_train_args[@]}" \
  --train-csv "$TRAINFULL" \
  --valid-csv "$VALID" \
  --test-csv "$VALID" \
  --refs-csv "$REFS" \
  --output-dir "$OUT/probe_frozen_head" \
  --probe-only \
  2>&1 | tee "$OUT/probe_frozen_head/probe.log"

mkdir -p "$OUT/smoke_train16_frozen"
PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${common_train_args[@]}" \
  --train-csv "$TRAIN16" \
  --valid-csv "$TRAIN16" \
  --test-csv "$TRAIN16" \
  --refs-csv "$REFS" \
  --output-dir "$OUT/smoke_train16_frozen" \
  --epochs 2 \
  --eval-every-epochs 1 \
  --max-frames 220 \
  2>&1 | tee "$OUT/smoke_train16_frozen/train.log"

"${UV_RUN[@]}" - "$OUT/probe_frozen_head/probe.json" "$OUT/smoke_train16_frozen/training_log.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path

probe = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
rows = list(csv.DictReader(Path(sys.argv[2]).open(newline="", encoding="utf-8")))
encoder_values = {row["encoder_trainable"] for row in rows if row.get("encoder_trainable")}
summary = {
    "probe_status": probe.get("status"),
    "trainable_parameter_count": probe.get("trainable_parameter_count"),
    "encoder_trainable_values": sorted(encoder_values),
    "passed": probe.get("status") == "pass" and encoder_values <= {"False"},
}
print(json.dumps(summary, indent=2), flush=True)
if not summary["passed"]:
    raise SystemExit(2)
PY

FULL_DIR="$OUT/full30341_frozen_from_cnvsrc2024"
mkdir -p "$FULL_DIR"
PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${common_train_args[@]}" \
  --train-csv "$TRAINFULL" \
  --valid-csv "$VALID" \
  --test-csv "$VALID" \
  --refs-csv "$REFS" \
  --output-dir "$FULL_DIR" \
  --epochs "$FULL_EPOCHS" \
  2>&1 | tee "$FULL_DIR/train.log"

BEST="$FULL_DIR/best_valid_checkpoint.pt"
run_eval "c68d_train_free_run_greedy" "$BEST" "$TRAINFULL" "$REFS"
run_eval "c68d_valid_shuffled_video_greedy" "$BEST" "$VALID_SHUFFLED" "$SHUFFLED_REFS"
run_eval "c68d_final_official_test_greedy" "$BEST" "$TEST" "$REFS"

"${UV_RUN[@]}" - "$OUT" "$C68C_OUT" "$GATE_VALID_PER" "$GATE_TRAIN_PER" "$GATE_TRAIN_IMPROVE" "$GATE_VISUAL_MARGIN" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO" <<'PY'
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
c68c = Path(sys.argv[2])
gate_valid = float(sys.argv[3])
gate_train = float(sys.argv[4])
gate_train_improve = float(sys.argv[5])
gate_visual_margin = float(sys.argv[6])
gate_min_len = float(sys.argv[7])
gate_max_len = float(sys.argv[8])

def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def speaker_report(pred_path: Path) -> dict:
    if not pred_path.exists():
        return {}
    buckets = defaultdict(list)
    with pred_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            speaker = row["sample_id"].split("_", maxsplit=1)[0]
            buckets[speaker].append(float(row["per"]))
    rows = [
        {"speaker": speaker, "sample_count": len(values), "mean_per": sum(values) / len(values)}
        for speaker, values in buckets.items()
    ]
    rows.sort(key=lambda item: item["mean_per"])
    return {"best": rows[:5], "worst": rows[-5:], "speaker_count": len(rows)}

c68d_valid = load(out / "full30341_frozen_from_cnvsrc2024" / "metrics.json")
c68d_train = load(out / "c68d_train_free_run_greedy" / "metrics.json")
c68d_shuffled = load(out / "c68d_valid_shuffled_video_greedy" / "metrics.json")
c68d_test = load(out / "c68d_final_official_test_greedy" / "metrics.json")
c68c_valid = load(c68c / "scale30341_from_scale16k_best" / "metrics.json")
c68c_train = load(c68c / "scale30341_train_free_run_greedy" / "metrics.json")
c68c_test = load(out / "c68c_final_official_test_greedy" / "metrics.json")

valid_per = c68d_valid.get("per")
train_per = c68d_train.get("per")
shuffled_per = c68d_shuffled.get("per")
ratio = c68d_valid.get("mean_hyp_ref_length_ratio")
visual_margin = None if valid_per is None or shuffled_per is None else shuffled_per - valid_per
train_improve = None
if train_per is not None and c68c_train.get("per") is not None:
    train_improve = c68c_train["per"] - train_per

conditions = {
    "valid_per_at_most_gate": valid_per is not None and valid_per <= gate_valid,
    "train_per_at_most_gate": train_per is not None and train_per <= gate_train,
    "train_improves_over_c68c": train_improve is not None and train_improve >= gate_train_improve,
    "visual_margin_at_least_gate": visual_margin is not None and visual_margin >= gate_visual_margin,
    "length_ratio_sane": ratio is not None and gate_min_len <= ratio <= gate_max_len,
    "invalid_rate_zero": c68d_valid.get("invalid_pinyin_token_rate") == 0.0,
}
hard_pass = all(conditions.values())
borderline = valid_per is not None and valid_per <= 0.71 and conditions["visual_margin_at_least_gate"]
summary = {
    "run_id": "C68D_frozen_encoder_head_diagnostic",
    "status": "passed_candidate" if hard_pass else ("borderline_roi_decision_needed" if borderline else "failed_stop_recipe"),
    "conditions": conditions,
    "c68c_valid": c68c_valid,
    "c68c_train_free_run": c68c_train,
    "c68c_official_test_greedy": c68c_test,
    "c68d_valid": c68d_valid,
    "c68d_train_free_run": c68d_train,
    "c68d_shuffled_valid": c68d_shuffled,
    "c68d_official_test_greedy": c68d_test,
    "visual_margin": visual_margin,
    "train_per_improvement_over_c68c": train_improve,
    "speaker_report": speaker_report(out / "full30341_frozen_from_cnvsrc2024" / "pinyin_predictions.csv"),
    "roi_audit": load(out / "roi_audit" / "roi_audit_summary.json"),
    "next_action": (
        "Run C68E discriminative last-block unfreeze only after ROI audit is clean."
        if hard_pass or borderline
        else "Stop current frozen CNVSRC2024 pinyin CTC recipe; prioritize ROI/preprocessing redesign or audio-distilled adaptation."
    ),
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"gate_summary": str(out / "gate_summary.json"), "status": summary["status"]}, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
