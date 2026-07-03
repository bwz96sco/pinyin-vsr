#!/usr/bin/env bash
set -euo pipefail

RUN_ID="C69_cnvsrc_schedule_repair"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
SEED="${SEED:-20260626}"
C68C_OUT="${C68C_OUT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run}"
SPLIT_ROOT="${SPLIT_ROOT:-$C68C_OUT/official_scale_splits_seed${SEED}}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-$C68C_OUT/scale30341_from_scale16k_best/best_valid_checkpoint.pt}"
C69_PARTS="${C69_PARTS:-A}"
FINALIZE="${FINALIZE:-0}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-4}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-1}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-2}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
MIN_LR_SCALE="${MIN_LR_SCALE:-0.10}"
GATE_VALID_PER="${GATE_VALID_PER:-0.70}"
C69A_ENCODER_LR="${C69A_ENCODER_LR:-0.00001}"
C69A_HEAD_LR="${C69A_HEAD_LR:-0.00005}"
C69B_FRONTEND_LR="${C69B_FRONTEND_LR:-0.000001}"
C69B_BOTTOM_LR="${C69B_BOTTOM_LR:-0.000001}"
C69B_MIDDLE_LR="${C69B_MIDDLE_LR:-0.000005}"
C69B_TOP_LR="${C69B_TOP_LR:-0.00002}"
C69B_HEAD_LR="${C69B_HEAD_LR:-0.0001}"
AVG_TOP_K="${AVG_TOP_K:-5}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\n" "$RUN_ID"
printf "started_at=%s\n" "$(date -Iseconds)"
printf "root=%s\n" "$ROOT"
printf "out=%s\n" "$OUT"
printf "base_checkpoint=%s\n" "$BASE_CHECKPOINT"
printf "c69_parts=%s\n" "$C69_PARTS"
printf "finalize=%s\n" "$FINALIZE"

UV_RUN=("$UV" run python)

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$BASE_CHECKPOINT" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  code/pinyin-vsr/scripts/average_cnvsrc_checkpoints.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

SPLIT_DATA="$SPLIT_ROOT/data"
TRAIN16="$SPLIT_DATA/train16.csv"
TRAINFULL="$SPLIT_DATA/train30341.csv"
VALID="$SPLIT_DATA/valid1959.csv"
TEST="$SPLIT_DATA/test3908.csv"
VALID_SHUFFLED="$SPLIT_DATA/valid1959_shuffled_video.csv"
REFS="$SPLIT_DATA/pinyin_refs_c68c.csv"
SHUFFLED_REFS="$SPLIT_DATA/pinyin_refs_valid_shuffled_video.csv"

for path in "$TRAIN16" "$TRAINFULL" "$VALID" "$TEST" "$VALID_SHUFFLED" "$REFS" "$SHUFFLED_REFS"; do
  if [[ ! -f "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

{
  printf "git_head="
  git rev-parse HEAD || true
  printf "cnvsrc_git_head="
  git -C "$CNVSRC_ROOT" rev-parse HEAD || true
  printf "base_checkpoint_sha="
  sha256sum "$BASE_CHECKPOINT" | awk '{print $1}'
  wc -l "$TRAINFULL" "$VALID" "$TEST" "$UNITS"
  nvidia-smi || true
} | tee "$OUT/preflight.log"

common_args=(
  --cnvsrc-root "$CNVSRC_ROOT"
  --config-path "$CONFIG"
  --units-path "$UNITS"
  --data-root "$DATA_ROOT"
  --device "$DEVICE"
  --seed "$SEED"
  --batch-size "$BATCH_SIZE"
  --eval-batch-size "$EVAL_BATCH_SIZE"
  --weight-decay "$WEIGHT_DECAY"
  --grad-clip "$GRAD_CLIP"
  --freeze-encoder-epochs 0
  --trainable-scope all
  --max-frames "$MAX_FRAMES"
  --frame-size "$FRAME_SIZE"
  --video-reader opencv
  --num-workers "$NUM_WORKERS"
  --decode-mode ctc_greedy
  --mtlalpha 1.0
  --eval-every-epochs "$EVAL_EVERY_EPOCHS"
  --eval-progress-every 250
  --lr-scheduler warmup_cosine
  --warmup-ratio "$WARMUP_RATIO"
  --min-lr-scale "$MIN_LR_SCALE"
  --early-stop-patience "$EARLY_STOP_PATIENCE"
  --save-best-checkpoint
  --save-eval-checkpoints
  --test-best-checkpoint
)

run_probe() {
  local run_dir="$OUT/preflight_probe_c69a"
  mkdir -p "$run_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${common_args[@]}" \
    --checkpoint-path "$BASE_CHECKPOINT" \
    --train-csv "$TRAINFULL" \
    --valid-csv "$VALID" \
    --test-csv "$VALID" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --epochs 1 \
    --lr "$C69A_ENCODER_LR" \
    --optimizer-profile encoder_head \
    --encoder-lr "$C69A_ENCODER_LR" \
    --head-lr "$C69A_HEAD_LR" \
    --probe-only \
    2>&1 | tee "$run_dir/probe.log"
}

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

run_c69a() {
  local run_dir="$OUT/c69a_low_lr_from_c68c_best"
  mkdir -p "$run_dir"
  printf "stage=c69a started_at=%s\n" "$(date -Iseconds)" | tee "$run_dir/stage.log"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${common_args[@]}" \
    --checkpoint-path "$BASE_CHECKPOINT" \
    --train-csv "$TRAINFULL" \
    --valid-csv "$VALID" \
    --test-csv "$VALID" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --epochs "$EPOCHS" \
    --lr "$C69A_ENCODER_LR" \
    --optimizer-profile encoder_head \
    --encoder-lr "$C69A_ENCODER_LR" \
    --head-lr "$C69A_HEAD_LR" \
    2>&1 | tee "$run_dir/train.log"
  run_eval "c69a_valid_shuffled_video_greedy" "$run_dir/best_valid_checkpoint.pt" "$VALID_SHUFFLED" "$SHUFFLED_REFS"
  printf "stage=c69a finished_at=%s\n" "$(date -Iseconds)" | tee -a "$run_dir/stage.log"
}

run_c69b() {
  local run_dir="$OUT/c69b_layerwise_lr_from_c68c_best"
  mkdir -p "$run_dir"
  printf "stage=c69b started_at=%s\n" "$(date -Iseconds)" | tee "$run_dir/stage.log"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${common_args[@]}" \
    --checkpoint-path "$BASE_CHECKPOINT" \
    --train-csv "$TRAINFULL" \
    --valid-csv "$VALID" \
    --test-csv "$VALID" \
    --refs-csv "$REFS" \
    --output-dir "$run_dir" \
    --epochs "$EPOCHS" \
    --lr "$C69B_BOTTOM_LR" \
    --optimizer-profile c69_layerwise \
    --frontend-lr "$C69B_FRONTEND_LR" \
    --encoder-bottom-lr "$C69B_BOTTOM_LR" \
    --encoder-middle-lr "$C69B_MIDDLE_LR" \
    --encoder-top-lr "$C69B_TOP_LR" \
    --head-lr "$C69B_HEAD_LR" \
    2>&1 | tee "$run_dir/train.log"
  run_eval "c69b_valid_shuffled_video_greedy" "$run_dir/best_valid_checkpoint.pt" "$VALID_SHUFFLED" "$SHUFFLED_REFS"
  printf "stage=c69b finished_at=%s\n" "$(date -Iseconds)" | tee -a "$run_dir/stage.log"
}

run_c69c() {
  local run_dir="$OUT/c69c_avg_top5_c69ab"
  mkdir -p "$run_dir"
  "${UV_RUN[@]}" code/pinyin-vsr/scripts/average_cnvsrc_checkpoints.py \
    --run-dir "$OUT/c69a_low_lr_from_c68c_best" \
    --run-dir "$OUT/c69b_layerwise_lr_from_c68c_best" \
    --top-k "$AVG_TOP_K" \
    --output-checkpoint "$run_dir/averaged_checkpoint.pt" \
    --output-audit "$run_dir/average_audit.json"
  run_eval "c69c_avg_valid_greedy" "$run_dir/averaged_checkpoint.pt" "$VALID" "$REFS"
  run_eval "c69c_avg_valid_shuffled_video_greedy" "$run_dir/averaged_checkpoint.pt" "$VALID_SHUFFLED" "$SHUFFLED_REFS"
}

write_summary() {
  "${UV_RUN[@]}" - "$OUT" "$GATE_VALID_PER" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
gate = float(sys.argv[2])
rows = []
for name, rel, ckpt_rel, shuffle_rel in [
    ("c69a", "c69a_low_lr_from_c68c_best", "c69a_low_lr_from_c68c_best/best_valid_checkpoint.pt", "c69a_valid_shuffled_video_greedy"),
    ("c69b", "c69b_layerwise_lr_from_c68c_best", "c69b_layerwise_lr_from_c68c_best/best_valid_checkpoint.pt", "c69b_valid_shuffled_video_greedy"),
    ("c69c", "c69c_avg_valid_greedy", "c69c_avg_top5_c69ab/averaged_checkpoint.pt", "c69c_avg_valid_shuffled_video_greedy"),
]:
    metrics_path = out / rel / "metrics.json"
    if not metrics_path.exists():
        continue
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    shuffled_path = out / shuffle_rel / "metrics.json"
    shuffled = json.loads(shuffled_path.read_text(encoding="utf-8")) if shuffled_path.exists() else {}
    rows.append({
        "name": name,
        "metrics_path": str(metrics_path),
        "checkpoint_path": str(out / ckpt_rel),
        "valid_per": metrics.get("per"),
        "best_valid_per": metrics.get("best_valid_per"),
        "short_hypothesis_rate": metrics.get("short_hypothesis_rate"),
        "mean_hyp_ref_length_ratio": metrics.get("mean_hyp_ref_length_ratio"),
        "invalid_pinyin_token_rate": metrics.get("invalid_pinyin_token_rate"),
        "shuffled_valid_per": shuffled.get("per"),
        "visual_margin": None if metrics.get("per") is None or shuffled.get("per") is None else shuffled.get("per") - metrics.get("per"),
    })
valid_rows = [row for row in rows if row.get("valid_per") is not None]
best = min(valid_rows, key=lambda row: row["valid_per"]) if valid_rows else None
summary = {
    "run_id": "C69_cnvsrc_schedule_repair",
    "status": "running_or_partial" if best is None else ("passed_valid_gate" if best["valid_per"] < gate else "valid_gate_not_yet_passed"),
    "gate_valid_per": gate,
    "rows": rows,
    "best": best,
    "test_allowed": bool(best and best["valid_per"] < gate),
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
(out / "best_selection.json").write_text(json.dumps(best or {}, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY
}

run_probe

if [[ " $C69_PARTS " == *" A "* ]]; then
  run_c69a
fi
if [[ " $C69_PARTS " == *" B "* ]]; then
  run_c69b
fi
if [[ " $C69_PARTS " == *" C "* ]]; then
  run_c69c
fi

write_summary

if [[ "$FINALIZE" == "1" ]]; then
  BEST_CHECKPOINT="$("${UV_RUN[@]}" - "$OUT/best_selection.json" <<'PY'
import json, sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(payload.get("checkpoint_path", ""))
PY
)"
  TEST_ALLOWED="$("${UV_RUN[@]}" - "$OUT/gate_summary.json" <<'PY'
import json, sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("1" if payload.get("test_allowed") else "0")
PY
)"
  if [[ "$TEST_ALLOWED" == "1" && -n "$BEST_CHECKPOINT" && -f "$BEST_CHECKPOINT" ]]; then
    run_eval "c69_final_official_test_greedy" "$BEST_CHECKPOINT" "$TEST" "$REFS"
    write_summary
  else
    printf "FINALIZE requested but test gate not passed; skip official test.\n"
  fi
fi

date -Iseconds > "$OUT/finished_at.txt"
